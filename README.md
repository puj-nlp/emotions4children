# Emotions4Children

This project presents a multimodal system for emotion classification based on children's textual and visual expressions. The system integrates deep learning models for text (BERT), image (Swin Transformer), and a multimodal fusion model to provide a more comprehensive understanding of emotional states.

The solution includes data processing, model development, data collection and cleaning and a user interface designed to support the interpretation of children's emotions in educational contexts.

---

## 📁 Project Structure

The repository is organized into four main folders:

### 1. `Data Organized`
This folder contains the datasets used throughout the project.

- Structured data for both text and image modalities.
- Includes preprocessing outputs and aligned multimodal samples (text–image pairs).
- Used for training, validation, and evaluation of the models.

---

### 2. `Notebooks`
This folder includes all the Jupyter notebooks used during the development of the project.

- Data preprocessing and exploration.
- Training and evaluation of:
  - Text models
  - Image models
  - Multimodal model
- Performance analysis and experimentation.

These notebooks document the full research and development pipeline.

---

### 3. `Front`
This folder contains the user interface of the system.

- Developed using HTML, CSS, and JavaScript.
- Provides an interactive chat-like interface where users can:
  - Input text
  - Upload images (children’s drawings)
  - Perform multimodal analysis

####  How to run the interface

1. Open the folder in a code editor (e.g., VS Code).
2. Use **Live Server** to run the `index.html`.
3. Make sure the backend service is running (see next section).

---

### 4. `Model Service`
This folder contains the backend service responsible for model inference.

- Built using **FastAPI**.
- Integrates:
  - BERT (text classification)
  - Swin Transformer (image classification)
  - Multimodal fusion model
- Includes model weights and inference pipelines.
- Provides API endpoints for:
  - Text analysis
  - Image analysis
  - Multimodal analysis

#### 🐳  Running the backend with Docker

1. Navigate to the `Model Service` folder.
2. Build and run the container:

```bash
docker compose up --build
```
3. The API will be available at:

```bash
http://localhost:8000
```

## ⚙️ System Workflow

1. The user interacts with the interface (Front).
2. Input (text, image, or both) is sent to the backend API.
3. The backend processes the input using:
   - BERT (text classification)
   - Swin Transformer (image classification)
   - Multimodal fusion model
4. The system returns:
   - Predicted emotion
   - Class probabilities
   - Natural language explanation
   - Visual relevance map (for image-based inputs)

---

## 🧠 Models Used

- **Text Model:** Fine-tuned BERT
- **Image Model:** Swin Transformer (fine-tuned)
- **Multimodal Model:** Late fusion architecture combining text and image embeddings

---

## Objective

The goal of this project is to develop a multimodal model that integrates both text and visual (drawing) modalities in order to enrich the interpretation of emotional representations of children.

---

## Disclaimer

This system is intended as a **support tool** and does not replace professional psychological or educational assessment. The predictions are probabilistic and should be interpreted with caution.

---

##  Author

Juan José Gómez Arenas

## Contributors
Luis Gabriel Moreno Sandoval
Karen Garnica Torres