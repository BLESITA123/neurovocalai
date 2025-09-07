# Use an official Python runtime as a parent image
FROM python:3.11-slim

# Install system dependencies for Praat and FFmpeg [cite: 1]
# Praat is needed for parselmouth, and ffmpeg is needed for pydub [cite: 1]
RUN apt-get update && apt-get install -y \
    praat \
    ffmpeg && \
    rm -rf /var/lib/apt/lists/*

# Set the working directory in the container [cite: 1]
WORKDIR /app

# Copy requirements first to leverage Docker's layer caching
COPY requirements.txt .

# Install any needed packages specified in requirements.txt 
RUN pip install --no-cache-dir -r requirements.txt

# Copy the current directory contents into the container at /app 
COPY . .

# --- THIS IS THE DEBUGGING STEP ---
# List all files to verify that the models were copied correctly.
RUN ls -la

# Make port 8080 available to the world outside this container (good for documentation) 
EXPOSE 8080

# Run gunicorn, binding to the port specified by the PORT environment variable
# This is the key fix for Google Cloud Run compatibility
CMD exec gunicorn --bind :$PORT --workers 1 --threads 8 --timeout 0 app:app