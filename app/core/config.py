from pydantic import SecretStr
from pydantic_settings import BaseSettings,SettingsConfigDict

class Settings(BaseSettings):
     model_config = SettingsConfigDict( 
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",  # متغیرهای اضافی (REDIS_URL، JWT_* و ...) خطا ایجاد نکنند؛ ماژول‌های RAG خودشان از محیط می‌خوانند
     )
     database_url:str
     secret_key: SecretStr 
     algorithem: str = "HS256"
     access_token_expire_minutes: int = 30
     rabbitmq_url: str = "amqp://guest:guest@rabbitmq:5672//"  # Celery broker و exchange رویدادها
     max_upload_size: int = 5 * 1024 * 1024  # 5 MB
     
     reset_token_expire_minutes:int = 60 
     
     mail_server:str = "localhost"
     mail_port:int = 587
     mail_username:str =""
     mail_password:SecretStr= SecretStr("")
     mail_from:str="noreply@example.com"
     mail_use_tls:bool=True
     frontend_url:str="http://localhost:8000"
     

settings = Settings()    #type: ignore[call-arg] #load settings from .env file