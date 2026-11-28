import modal

app = modal.App("disaster-tweet-classifier")
model_vol = modal.Volume.from_name("disaster-model-vol")

image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install(
        "fastapi>=0.115.0",
        "uvicorn[standard]>=0.30.0",
        "tensorflow-cpu>=2.16.1",
        "keras>=3.0.0",
        "keras-nlp>=0.14.0",
        "tokenizers>=0.19.0",
        "contractions>=0.1.73",
        "langdetect>=1.0.9",
        "pydantic>=2.7.0",
        "numpy>=1.26.0",
    )
    .add_local_file("app.py", remote_path="/root/app.py")
    .add_local_file("inference_config.json", remote_path="/root/inference_config.json")
    .add_local_dir("disaster_distilbert_preset", remote_path="/root/disaster_distilbert_preset")
)

@app.function(
    image=image,
    memory=4096,
    scaledown_window=120,
)
@modal.asgi_app()
def fastapi_app():
    import sys
    sys.path.insert(0, "/root")
    from app import app as web_app
    return web_app