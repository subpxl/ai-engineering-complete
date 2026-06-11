from celery import Celery

# Initialize Celery app
# We use "amqp://guest:guest@localhost:5672//" for local development.
# In docker-compose, this will be overridden by the CELERY_BROKER_URL environment variable to use "rabbitmq" instead of "localhost"
celery = Celery(
    "ko_tasks",
    broker="amqp://guest:guest@localhost:5672//",
    include=["tasks.email_tasks"]
)
