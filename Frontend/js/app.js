// ============================
// CONFIGURACIÓN
// ============================
const API_URL_AUTO = 'http://localhost:8000/predict_auto/';
const API_URL_TEXT = 'http://localhost:8000/predict_text/';
const API_URL_IMAGE = 'http://localhost:8000/predict_image/';
const API_URL_MULTIMODAL = 'http://localhost:8000/predict_explained/';

// ============================
// ELEMENTOS DEL DOM
// ============================
const messagesContainer = document.getElementById('messagesContainer');
const welcomeMessage = document.getElementById('welcomeMessage');
const messageInput = document.getElementById('messageInput');
const sendBtn = document.getElementById('sendBtn');
const attachBtn = document.getElementById('attachBtn');
const fileInput = document.getElementById('fileInput');
const imagePreviewContainer = document.getElementById('imagePreviewContainer');
const imagePreview = document.getElementById('imagePreview');
const removeImageBtn = document.getElementById('removeImageBtn');
const loadingOverlay = document.getElementById('loadingOverlay');

// ============================
// ESTADO DE LA APLICACIÓN
// ============================
let selectedImage = null;
let selectedImageFile = null;

// ============================
// EVENT LISTENERS
// ============================
attachBtn.addEventListener('click', () => {
    fileInput.click();
});

fileInput.addEventListener('change', handleImageSelect);
removeImageBtn.addEventListener('click', removeImage);
messageInput.addEventListener('input', updateSendButtonState);
messageInput.addEventListener('keypress', (e) => {
    if (e.key === 'Enter' && !sendBtn.disabled) {
        handleSendMessage();
    }
});
sendBtn.addEventListener('click', handleSendMessage);

// ============================
// FUNCIONES PRINCIPALES
// ============================

function handleImageSelect(event) {
    const file = event.target.files[0];
    if (file && file.type.startsWith('image/')) {
        selectedImageFile = file;
        const reader = new FileReader();
        reader.onload = (e) => {
            selectedImage = e.target.result;
            imagePreview.src = selectedImage;
            imagePreviewContainer.style.display = 'block';
            updateSendButtonState();
        };
        reader.readAsDataURL(file);
    }
}

function removeImage() {
    selectedImage = null;
    selectedImageFile = null;
    imagePreview.src = '';
    imagePreviewContainer.style.display = 'none';
    fileInput.value = '';
    updateSendButtonState();
}

function updateSendButtonState() {
    const hasText = messageInput.value.trim().length > 0;
    const hasImage = selectedImage !== null;
    sendBtn.disabled = !hasText && !hasImage;
}

async function handleSendMessage() {
    const text = messageInput.value.trim();
    const image = selectedImageFile;

    if (!text && !image) return;

    // Ocultar mensaje de bienvenida
    if (welcomeMessage) welcomeMessage.style.display = 'none';

    // Agregar mensaje del usuario
    addUserMessage(text, selectedImage);

    // Limpiar inputs
    const textToSend = text || 'Sin texto';
    const imageToSend = image;
    messageInput.value = '';
    removeImage();

    // Mostrar indicador de carga
    const loadingMsg = addLoadingMessage();

    try {
        // Determinar API según el tipo de entrada
        let API_URL;
        if (text && image) {
            API_URL = API_URL_MULTIMODAL;  // texto + imagen
        } else if (text) {
            API_URL = API_URL_TEXT;        // solo texto
        } else if (image) {
            API_URL = API_URL_IMAGE;       // solo imagen
        } else {
            API_URL = API_URL_AUTO;
        }

        // Preparar FormData
        const formData = new FormData();
        formData.append('text', textToSend);
        if (imageToSend) formData.append('image', imageToSend);

        // Llamar al backend
        const response = await fetch(API_URL, {
            method: 'POST',
            body: formData
        });

        if (!response.ok) {
            throw new Error(`Error ${response.status}: ${response.statusText}`);
        }

        const data = await response.json();

        // Quitar loading
        loadingMsg.remove();

        // Mostrar respuesta
        addBotMessage(data);

    } catch (error) {
        console.error('Error:', error);
        loadingMsg.remove();
        addErrorMessage(error.message);
    }
}


// ============================
// FUNCIONES DE MENSAJES
// ============================

function addUserMessage(text, image) {
    const messageDiv = document.createElement('div');
    messageDiv.className = 'message user';

    let content = '';
    if (text) {
        content += `<div class="message-text">${escapeHtml(text)}</div>`;
    }
    if (image) {
        content += `<img src="${image}" alt="Imagen enviada" class="message-image">`;
    }

    messageDiv.innerHTML = `
        <div class="message-bubble">
            ${content}
            <div class="message-timestamp">${getCurrentTime()}</div>
        </div>
    `;

    messagesContainer.appendChild(messageDiv);
    scrollToBottom();
}

function addBotMessage(data) {
    const messageDiv = document.createElement('div');
    messageDiv.className = 'message bot';

    const emotionIcons = {
        felicidad: '😊',
        tristeza: '😢',
        miedo: '😨',
        sorpresa: '😮',
        enojo: '😠',
        calma: '😌'
    };

    const emotionLabels = {
        felicidad: 'Felicidad',
        tristeza: 'Tristeza',
        miedo: 'Miedo',
        sorpresa: 'Sorpresa',
        enojo: 'Enojo',
        calma: 'Calma'
    };

    const emotion = data.emotion;
    const emotionIcon = emotionIcons[emotion] || '🎭';
    const emotionName = emotionLabels[emotion] || emotion;

    const probs = data.probabilities || {};
    const confidence = Math.max(...Object.values(probs)) * 100;

    const emotionBarsHtml = Object.entries(probs).map(([key, value]) => {
        const percent = (value * 100).toFixed(1);
        return `
            <div class="progress-item">
                <div class="progress-label">
                    <span>${emotionIcons[key] || '🎭'} ${emotionLabels[key] || key}</span>
                    <span>${percent}%</span>
                </div>
                <div class="progress-bar">
                    <div class="progress-fill ${key}" style="width: ${percent}%"></div>
                </div>
            </div>
        `;
    }).join('');

    let topWordsHtml = '';
    if (data.top_words && data.top_words.length > 0) {
        topWordsHtml = `
            <div class="top-words">
                Palabras clave: <strong>${data.top_words.join(', ')}</strong>
            </div>
        `;
    }
    let alertHtml = '';
    if (data.alert_analysis) {
        const alert = data.alert_analysis;
        const alertPercent = (alert.alert_probability * 100).toFixed(1);

        alertHtml = `
            <div class="${alert.alert ? 'alert-box active-alert' : 'alert-box no-alert'}">
                <div class="alert-title">
                    ${alert.alert ? '⚠️ Posible señal de alerta' : '✅ Sin alerta significativa'}
                </div>
                <div class="alert-message">
                    ${escapeHtml(alert.alert_message)}
                </div>
                <div class="alert-probability">
                    Probabilidad de alerta: <strong>${alertPercent}%</strong>
                </div>
            </div>
        `;
    }

    messageDiv.innerHTML = `
        <div class="message-bubble">
            <div class="emotion-result">
                <div class="emotion-header">
                    <span class="emotion-icon">${emotionIcon}</span>
                    <span>${emotionName}</span>
                </div>

                <div class="emotion-stats">
                    <div class="stat-row">
                        <span>Confianza:</span>
                        <span class="stat-value">${confidence.toFixed(1)}%</span>
                    </div>
                </div>

                <div class="progress-bar-container">
                    ${emotionBarsHtml}
                </div>

                ${data.explanation ? `
                    <div class="explanation-text">
                        ${escapeHtml(data.explanation)}
                    </div>
                ` : ''}
                ${alertHtml}

                ${data.modality_contributions ? `
                    <div class="modality-contributions">
                        📊 Contribución: Texto ${(data.modality_contributions.text * 100).toFixed(0)}% | 
                        Imagen ${(data.modality_contributions.image * 100).toFixed(0)}%
                    </div>
                ` : ''}

                ${topWordsHtml}

                ${data.heatmap_image ? `
                    <div class="heatmap-container">
                        <p class="heatmap-title">Imagen analizada y regiones visuales más relevantes:</p>

                        ${data.original_image ? `
                            <div class="image-comparison">
                                <div>
                                    <p class="image-label">Imagen original</p>
                                    <img src="data:image/png;base64,${data.original_image}" 
                                        alt="Imagen original" 
                                        class="message-image original-analysis-image">
                                </div>

                                <div>
                                    <p class="image-label">Mapa de calor</p>
                                    <img src="data:image/png;base64,${data.heatmap_image}" 
                                        alt="Mapa de calor" 
                                        class="message-image heatmap-image">
                                </div>
                            </div>
                        ` : `
                            <img src="data:image/png;base64,${data.heatmap_image}" 
                                alt="Mapa de calor" 
                                class="message-image heatmap-image">
                        `}
                    </div>
                ` : ''}
            </div>
            <div class="message-timestamp">${getCurrentTime()}</div>
        </div>
    `;

    messagesContainer.appendChild(messageDiv);
    scrollToBottom();
}

function addLoadingMessage() {
    const loadingDiv = document.createElement('div');
    loadingDiv.className = 'loading-message';
    loadingDiv.innerHTML = `
        <div class="loading-bubble">
            <div class="loading-dots">
                <div class="dot"></div>
                <div class="dot"></div>
                <div class="dot"></div>
            </div>
        </div>
    `;
    messagesContainer.appendChild(loadingDiv);
    scrollToBottom();
    return loadingDiv;
}

function addErrorMessage(errorMsg) {
    const messageDiv = document.createElement('div');
    messageDiv.className = 'message bot';
    messageDiv.innerHTML = `
        <div class="message-bubble">
            <div class="error-message">
                <div class="emotion-header">
                    <span class="emotion-icon">❌</span>
                    <span>Error</span>
                </div>
                <p style="margin-top: 0.75rem;">
                    ${escapeHtml(errorMsg)}
                </p>
                <p style="margin-top: 0.5rem; font-size: 0.85rem; opacity: 0.8;">
                    Asegúrate de que el servidor FastAPI esté corriendo en http://localhost:8000
                </p>
            </div>
            <div class="message-timestamp">${getCurrentTime()}</div>
        </div>
    `;
    messagesContainer.appendChild(messageDiv);
    scrollToBottom();
}

// ============================
// FUNCIONES AUXILIARES
// ============================

function scrollToBottom() {
    messagesContainer.scrollTop = messagesContainer.scrollHeight;
}

function getCurrentTime() {
    const now = new Date();
    return now.toLocaleTimeString('es-ES', { 
        hour: '2-digit', 
        minute: '2-digit' 
    });
}

function escapeHtml(text) {
    const div = document.createElement('div');
    div.textContent = text;
    return div.innerHTML;
}

// ============================
// INICIALIZACIÓN
// ============================
console.log('🎭 Chat de Clasificación de Emociones inicializado');
console.log('🔗 API URL:', API_URL_AUTO);
updateSendButtonState();