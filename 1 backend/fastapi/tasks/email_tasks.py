import time
from core.celery_app import celery

@celery.task
def send_order_confirmation(order_id: int, user_email: str):
    print(f"[Celery Worker] Starting email task for order {order_id} to {user_email}...")
    
    # Simulate a slow email sending process (e.g. 5 seconds)
    time.sleep(5) 
    
    print(f"[Celery Worker] Successfully sent email for order {order_id} to {user_email}!")
    return True
