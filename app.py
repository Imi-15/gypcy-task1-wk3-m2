import streamlit as st
import torch
import torchvision.transforms as transforms
from torchvision import models
from PIL import Image
import requests

@st.cache_resource
def load_model():
    model = models.resnet18(pretrained=True)
    model.eval()
    return model

@st.cache_data
def load_imagenet_classes():
    url = "https://raw.githubusercontent.com/pytorch/hub/master/imagenet_classes.txt"
    try:
        response = requests.get(url, timeout=10)
        response.raise_for_status()
        return [line.strip() for line in response.text.splitlines() if line.strip()]
    except Exception:
        return [f"Class {i}" for i in range(1000)]

@st.cache_resource
def build_transform():
    return transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])


def main():
    st.title("Image Classification App")
    st.write("Upload an image and the app will classify it using a pre-trained ResNet18 model.")

    uploaded_file = st.file_uploader("Choose an image...", type=["jpg", "jpeg", "png"])
    if uploaded_file is None:
        st.info("Please upload an image to get started.")
        return

    image = Image.open(uploaded_file).convert("RGB")
    st.image(image, caption="Uploaded Image", width=700)

    with st.spinner("Classifying image..."):
        try:
            img_tensor = build_transform()(image).unsqueeze(0)
            with torch.no_grad():
                outputs = load_model()(img_tensor)
                probabilities = torch.nn.functional.softmax(outputs[0], dim=0)
                top_prob, top_idx = torch.topk(probabilities, k=5)
                label_names = load_imagenet_classes()

            st.subheader("Top predictions")
            for prob, idx in zip(top_prob, top_idx):
                st.write(f"**{label_names[idx]}** — {prob.item() * 100:.2f}%")

        except Exception as exc:
            st.error(f"Classification failed: {exc}")


if __name__ == "__main__":
    main()
