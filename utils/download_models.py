import os
import boto3

def download_models():
    print("Downloading models from DigitalOcean Spaces...")

    session = boto3.session.Session()
    client = session.client(
        "s3",
        region_name=os.getenv("SPACES_REGION"),
        endpoint_url=f"https://{os.getenv('SPACES_REGION')}.digitaloceanspaces.com",
        aws_access_key_id=os.getenv("SPACES_KEY"),
        aws_secret_access_key=os.getenv("SPACES_SECRET")
    )

    bucket = os.getenv("SPACES_BUCKET")
    model_names = [
        "models/best_model_CBAM_front_new_loss_fp16.pth",
        "models/best_model_CBAM_side_new_loss_fp16.pth",
        "models/best_model_CBAM_top_new_loss_fp16.pth"
    ]

    for key in model_names:
        filename = key.split("/")[-1]  # local filename
        print(f"Downloading {filename} ...")

        try:
            client.download_file(bucket, key, f"models/{filename}")
            print(f"✓ Downloaded {filename}")
        except Exception as e:
            print(f"❌ Failed to download {filename}: {e}")

    print("Model download step complete.")


if __name__ == "__main__":
    download_models()
