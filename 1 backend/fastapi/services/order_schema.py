from app.repositories.order_repository import (OrderRepository)

class OrderService:

    def __init__(self):
        self.repository=OrderRepository()

    def create_order(
            self,
            db,
            order_data
    ):
        if order_data.quantity<=0:
            raise ValueError(
                "quantity must be greater than zero"
            )
        
        return self.repository.create(
            db=db,
            product_name=order_data.product_name,
            quantity=order_data.quantity
        )
    
    def get_orders(
            self,
            db
    ):
        return self.repository.get_all(db)
    
    def get_order(
            self,
            db,
            order_id
    ):
        return self.repository.get_by_id(db,order_id)