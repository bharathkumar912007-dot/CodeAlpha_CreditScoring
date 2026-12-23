"""Standalone training script to generate models/model.pkl locally or in Colab."""
from app import load_or_train_model, MODEL_PATH, META_PATH

if __name__ == "__main__":
    if MODEL_PATH.exists():
        MODEL_PATH.unlink()
    load_or_train_model()
    print(f"Saved model to {MODEL_PATH}")
    print(f"Saved metadata to {META_PATH}")
