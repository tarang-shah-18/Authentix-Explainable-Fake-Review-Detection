document.addEventListener('DOMContentLoaded', () => {
    const reviewInput = document.getElementById('review-text');
    const charCount = document.getElementById('char-count');
    const analyzeBtn = document.getElementById('analyze-btn');
    const resultsContainer = document.getElementById('results-container');
    const resultCard = document.querySelector('.result-card');
    const predictionLabel = document.getElementById('prediction-label');
    const scoreLabel = document.getElementById('authenticity-score-label');
    const scoreBar = document.getElementById('score-bar');
    const highlightedTextEl = document.getElementById('highlighted-text');
    const topWordsGrid = document.getElementById('top-words-grid');
    const errorMessage = document.getElementById('error-message');

    // API Configuration
    const API_URL = 'http://127.0.0.1:5000/predict';

    // 1. Real-time Character Count
    reviewInput.addEventListener('input', () => {
        const length = reviewInput.value.length;
        charCount.textContent = `${length} characters`;
    });

    // 2. Analyze Submission
    analyzeBtn.addEventListener('click', async () => {
        const text = reviewInput.value.trim();
        
        if (!text) {
            alert('Please enter some text to analyze.');
            return;
        }

        // UI State: Loading
        analyzeBtn.classList.add('loading');
        analyzeBtn.disabled = true;
        resultsContainer.classList.add('hidden');
        errorMessage.classList.add('hidden');

        try {
            const response = await fetch(API_URL, {
                method: 'POST',
                headers: {
                    'Content-Type': 'application/json',
                },
                body: JSON.stringify({ text }),
            });

            if (!response.ok) {
                throw new Error(`Server error: ${response.status}`);
            }

            const data = await response.json();
            
            if (data.success) {
                displayResults(data);
            } else {
                throw new Error(data.error || 'Analysis failed');
            }

        } catch (error) {
            console.error('API Error:', error);
            errorMessage.classList.remove('hidden');
        } finally {
            analyzeBtn.classList.remove('loading');
            analyzeBtn.disabled = false;
        }
    });

    // 3. Display Results
    function displayResults(data) {
        resultsContainer.classList.remove('hidden');
        
        // Update Prediction & Score
        const isGenuine = data.prediction === 'genuine';
        predictionLabel.textContent = isGenuine ? 'Genuine Review' : 'Potential Fake';
        scoreLabel.textContent = `Authenticity: ${data.authenticity_score}`;
        
        // Visual indicators
        if (isGenuine) {
            resultCard.classList.remove('is-fake');
            updateIcon('checkmark');
        } else {
            resultCard.classList.add('is-fake');
            updateIcon('cross');
        }

        // Animate score bar
        const scoreValue = parseFloat(data.authenticity_score);
        setTimeout(() => {
            scoreBar.style.width = `${scoreValue}%`;
        }, 100);

        // Process Highlighted Text
        // The backend returns [word]* for suspicious words.
        // We replace it with <span class="suspicious-word">word</span>
        const formattedHtml = data.highlighted_text.replace(/\[([^\]]+)\]\*/g, '<span class="suspicious-word">$1</span>');
        highlightedTextEl.innerHTML = formattedHtml;

        // Render Top Contributing Words
        renderTopWords(data.analysis);

        // Smooth scroll to results
        resultsContainer.scrollIntoView({ behavior: 'smooth', block: 'start' });
    }

    // 4. Render Analysis Grid
    function renderTopWords(analysis) {
        topWordsGrid.innerHTML = '';
        
        analysis.forEach(item => {
            const isSuspicious = item.score < 0;
            const tagClass = isSuspicious ? 'tag-fake' : 'tag-valid';
            const labelText = isSuspicious ? 'Suspicious' : 'Authentic';
            
            const card = document.createElement('div');
            card.className = 'word-tag';
            card.innerHTML = `
                <span class="word-name">"${item.word}"</span>
                <span class="impact-label ${tagClass}">${labelText}</span>
            `;
            topWordsGrid.appendChild(card);
        });
    }

    // Utility: Update Icon
    function updateIcon(type) {
        const iconContainer = document.getElementById('status-icon');
        if (type === 'checkmark') {
            iconContainer.innerHTML = '<div class="status-icon status-valid">✓</div>';
        } else {
            iconContainer.innerHTML = '<div class="status-icon status-fake">✕</div>';
        }
    }
});
