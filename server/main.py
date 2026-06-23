import os
from dotenv import load_dotenv
load_dotenv()

http_proxy = os.getenv("HTTP_PROXY") or os.getenv("HTTPS_PROXY")
if http_proxy:
    try:
        import huggingface_hub
        huggingface_hub.configure_http_backend(proxy_url=http_proxy)
    except ImportError:
        pass

import uvicorn
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from server.app.api import router as api_router
from server.app.captions_ws import captions_ws_router
from server.app.lifespan import lifespan

app = FastAPI(lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(api_router)
app.include_router(captions_ws_router)

if __name__ == "__main__":
    host = os.getenv("FASTAPI_HOST", "0.0.0.0")
    port = int(os.getenv("FASTAPI_PORT", "8000"))
    uvicorn.run("server.main:app", host=host, port=port, reload=False)
