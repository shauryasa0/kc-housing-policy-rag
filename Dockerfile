# Hugging Face Spaces (Docker SDK) or any container host.
# Builds the corpus and indexes at image build time, then serves the Streamlit app on 7860.
FROM python:3.12-slim
WORKDIR /app
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu
COPY pyproject.toml README.md ./
COPY src ./src
RUN pip install --no-cache-dir -e ".[app]"
COPY data/sources.yaml ./data/sources.yaml
COPY app.py ./
# Optional: copy a fine-tuned embedding model into models/ and set KCRAG_EMBED_MODEL.
RUN kcrag all --delay 0.5 && kcrag index --model "${KCRAG_EMBED_MODEL:-BAAI/bge-small-en-v1.5}"
EXPOSE 7860
CMD ["streamlit", "run", "app.py", "--server.port=7860", "--server.address=0.0.0.0"]
