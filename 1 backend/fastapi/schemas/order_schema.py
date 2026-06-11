from pydantic import BaseModel, Field


class OrderCreate(BaseModel):
    product_name: str = Field(..., min_length=1, max_length=255)
    quantity: int = Field(..., gt=0)


class OrderResponse(BaseModel):
    id: int
    product_name: str
    quantity: int

    class Config:
        from_attributes = True
