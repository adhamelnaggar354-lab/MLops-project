# Use an official lightweight Python runtime as a parent image
FROM python:3.11-slim

# Set the working directory in the container
WORKDIR /app

# Copy the requirements file into the container
COPY requirements.txt .

# Install the specified packages in requirements.txt
RUN pip install --no-cache-dir -r requirements.txt

# Copy the entire project code and models into the container
COPY src/ ./src/
COPY models/ ./models/
COPY data/ ./data/

# Expose port 8000 for the FastAPI application
EXPOSE 8000

# Command to run the FastAPI application using uvicorn inside the container
CMD ["python", "-m", "uvicorn", "src.app:app", "--host", "0.0.0.0", "--port", "0.0.0.0"]