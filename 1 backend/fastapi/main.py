from fastapi import FastAPI

from db.database import Base, engine
from routes.users import router as users_router
from api.order_routes import router as orders_router
from api.examples import router as examples_router

Base.metadata.create_all(bind=engine)

app = FastAPI(title="KO Backend API")

app.include_router(users_router, prefix="/users", tags=["Users"])
app.include_router(orders_router, prefix="/orders", tags=["Orders"])
app.include_router(examples_router, prefix="/examples", tags=["Examples"])

