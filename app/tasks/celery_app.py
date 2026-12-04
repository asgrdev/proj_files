from __future__ import annotations

import os

from celery import Celery
from celery.signals import worker_init
from kombu import Exchange, Queue


# Keep the queue contract in one place. documents.py uses send_task(...,
# queue=INGESTION_QUEUE), so the queue that receives ingestion jobs must carry
# the dead-letter policy (not merely Celery's default queue).
INGESTION_TASK = "ingestion.process_document"
INGESTION_QUEUE = "ingestion.tasks"
INGESTION_DLQ = "ingestion.tasks.dlq"
INGESTION_DEAD_EXCHANGE = "ingestion.dead"

# [ASYNC-GUEST] Guest document processing reuses the existing durable queue.
GUEST_DOCUMENT_TASK = "guest_documents.process"

INGESTION_EXCHANGE = Exchange(
    INGESTION_QUEUE,
    type="direct",
    durable=True,
)
DEAD_EXCHANGE = Exchange(
    INGESTION_DEAD_EXCHANGE,
    type="direct",
    durable=True,
)

celery_app = Celery(
    "rag_ingestion",
    broker=os.getenv("RABBITMQ_URL", "amqp://guest:guest@rabbitmq:5672//"),
    backend=os.getenv("CELERY_RESULT_BACKEND") or None,
    # [ASYNC-GUEST] Register the new task module; no new Celery app is created.
    include=[
        "app.tasks.ingestion_tasks",
        "app.tasks.guest_document_tasks",
    ],
)

celery_app.conf.update(
    task_serializer="json",
    result_serializer="json",
    accept_content=["json"],
    result_backend=os.getenv("CELERY_RESULT_BACKEND") or None,
    task_acks_late=True,
    task_acks_on_failure_or_timeout=False,
    task_reject_on_worker_lost=True,
    worker_prefetch_multiplier=1,
    broker_connection_retry_on_startup=True,
    task_default_queue=INGESTION_QUEUE,
    task_default_exchange=INGESTION_QUEUE,
    task_default_exchange_type="direct",
    task_default_routing_key=INGESTION_QUEUE,
    task_queues=(
        Queue(
            INGESTION_QUEUE,
            INGESTION_EXCHANGE,
            routing_key=INGESTION_QUEUE,
            durable=True,
        ),
    ),
    task_routes={
        INGESTION_TASK: {"queue": INGESTION_QUEUE},
        # [ASYNC-GUEST] Guest tasks share the existing queue and DLQ policy.
        GUEST_DOCUMENT_TASK: {"queue": INGESTION_QUEUE},
    },
)


def declare_ingestion_dead_letter_topology(**_kwargs: object) -> None:
    """Declare the durable DLX and DLQ without adding the DLQ to worker queues.

    The main queue receives the DLX through the separately managed RabbitMQ
    policy. Keeping the DLQ out of ``task_queues`` is essential: Celery treats
    every queue there as a queue to consume.
    """
    with celery_app.connection_for_write() as connection:
        channel = connection.channel()
        try:
            channel.exchange_declare(
                exchange=INGESTION_DEAD_EXCHANGE,
                type="direct",
                durable=True,
                auto_delete=False,
            )
            channel.queue_declare(
                queue=INGESTION_DLQ,
                durable=True,
                exclusive=False,
                auto_delete=False,
            )
            channel.queue_bind(
                queue=INGESTION_DLQ,
                exchange=INGESTION_DEAD_EXCHANGE,
                routing_key=INGESTION_DLQ,
            )
        finally:
            channel.close()


@worker_init.connect(weak=False)
def _declare_ingestion_dead_letter_topology(**kwargs: object) -> None:
    # Fail worker startup if the broker topology cannot be prepared. Starting
    # without a DLQ would make the advertised failure-handling contract false.
    declare_ingestion_dead_letter_topology(**kwargs)
