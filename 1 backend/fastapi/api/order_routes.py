from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.orm import Session

from db.session import get_db
from schemas.order_schema import OrderCreate, OrderResponse
from services.order_service import OrderService
from tasks.email_tasks import send_order_confirmation

router = APIRouter()
service = OrderService()


@router.post("/", response_model=OrderResponse, status_code=201)
def create_order(order: OrderCreate, db: Session = Depends(get_db)):
    try:
        new_order = service.create_order(db, order)
        # Trigger Celery background task
        send_order_confirmation.delay(new_order.id, "user@example.com")
        return new_order
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))


@router.get("/", response_model=list[OrderResponse])
def get_orders(db: Session = Depends(get_db)):
    return service.get_orders(db)


@router.get("/{order_id}", response_model=OrderResponse)
def get_order(order_id: int, db: Session = Depends(get_db)):
    order = service.get_order(db, order_id)
    if not order:
        raise HTTPException(status_code=404, detail="Order not found")
    return order
