FROM python:3.12-slim

WORKDIR /app
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1

# The page only talks to the API, so it doesn't need the rest of requirements.txt.
RUN pip install --no-cache-dir streamlit==1.63.0 requests==2.34.2

COPY ui.py streamlit_app.py ./

EXPOSE 8501
CMD ["streamlit", "run", "streamlit_app.py", "--server.address=0.0.0.0", "--server.port=8501", "--server.headless=true"]
