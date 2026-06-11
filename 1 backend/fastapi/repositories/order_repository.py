from sqlalchemy.orm import Session

from models.order_model import Order


class OrderRepository:

    def create(self, db: Session, product_name: str, quantity: int):
        order = Order(product_name=product_name, quantity=quantity)
        db.add(order)
        db.commit()
        db.refresh(order)
        return order

    def get_all(self, db: Session):
        return db.query(Order).all()

    def get_by_id(self, db: Session, order_id: int):
        return db.query(Order).filter(Order.id == order_id).first()
