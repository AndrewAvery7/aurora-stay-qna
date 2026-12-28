# Slim Python base image
FROM python:3.13.15-slim

# All application files live in /app
WORKDIR /app

# Install the pinned dependencies first, then copy the application
COPY requirements.txt .
RUN pip install --no-cache-dir --upgrade pip
RUN pip install --no-cache-dir -r requirements.txt
COPY . .

# Port of the Streamlit interface
EXPOSE 8501

# 0.0.0.0 makes the app reachable from outside the container.
# XSRF protection is off because the Codespaces URL differs from the container's own address. That is acceptable for a
# short test without logins; it has to be switched on again before staff accounts are added.
CMD ["streamlit", "run", "app.py", "--server.port=8501", "--server.address=0.0.0.0", "--server.enableXsrfProtection=false", "--browser.gatherUsageStats=false", "--client.toolbarMode=minimal"]
