# Lightweight version using RunPod's base image
FROM runpod/pytorch:2.0.1-py3.10-cuda11.8.0-devel-ubuntu22.04

# Set working directory
WORKDIR /app

# Copy requirements and install dependencies
COPY requirements.txt .
RUN pip install -r requirements.txt

# Install additional dependencies for your models
RUN pip install --no-cache-dir \
    supervision \
    runpod

# Create models directory
RUN mkdir -p /app/models

# Copy your handler script
COPY handler.py .

# Copy your model files (uncomment and adjust paths as needed)
COPY models/checkpoint_best_ema.pth /app/models/
COPY models/sam2.1_b.pt /app/models/

# # Download SAM2 model if not copying manually
# RUN wget -O /app/models/sam2_l.pt https://dl.fbaipublicfiles.com/segment_anything_2/072824/sam2_l.pt

# If you need to install RF-DETR from source
# RUN git clone https://github.com/your-repo/rf-detr.git && \
#     cd rf-detr && \
#     pip install -e .

# Run the handler
CMD ["python", "handler.py"]