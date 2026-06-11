import asyncio
from fastapi import APIRouter, WebSocket, WebSocketDisconnect

router = APIRouter()

# ---------------------------------------------------------
# 1. APIs Module Example (Standard REST Endpoint)
# ---------------------------------------------------------
@router.get("/hello/{name}")
async def say_hello(name: str):
    """
    A simple API endpoint demonstrating how to modularize routes.
    """
    return {"message": f"Hello {name}, this is a modular API endpoint"}


# ---------------------------------------------------------
# 2. Minimal Asyncio Example (Concurrent Execution)
# ---------------------------------------------------------
@router.get("/async-demo")
async def asyncio_demo():
    """
    Minimal asyncio example showing how to run tasks concurrently.
    This simulates fetching data from two different sources at the same time.
    """
    async def fake_db_call(task_id: int, delay: int):
        print(f"Task {task_id}: Starting (will take {delay}s)...")
        # await asyncio.sleep() frees up the event loop to do other things while waiting
        await asyncio.sleep(delay) 
        print(f"Task {task_id}: Done!")
        return f"Data from task {task_id}"

    # asyncio.gather runs these at the SAME TIME.
    # Total time will be ~2 seconds (the longest delay), NOT 1 + 2 = 3 seconds.
    results = await asyncio.gather(
        fake_db_call(task_id=1, delay=1),
        fake_db_call(task_id=2, delay=2)
    )
    
    return {
        "message": "Async tasks completed concurrently in ~2 seconds!",
        "results": results
    }


# ---------------------------------------------------------
# 3. Simple WebSocket Example (Real-time Communication)
# ---------------------------------------------------------
@router.websocket("/ws")
async def websocket_endpoint(websocket: WebSocket):
    """
    A simple WebSocket endpoint that echoes messages back to the client.
    """
    await websocket.accept()
    try:
        while True:
            # Wait for a message from the client
            data = await websocket.receive_text()
            
            # Send a reply back immediately
            await websocket.send_text(f"Server received: {data}")
            
    except WebSocketDisconnect:
        print("WebSocket Client disconnected")
