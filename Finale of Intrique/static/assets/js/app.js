// script.js
document.addEventListener("DOMContentLoaded", function () {
    const errorMessage = document.querySelector('.error');
    if (errorMessage) {
        errorMessage.style.opacity = 1;
        setTimeout(() => {
            errorMessage.style.opacity = 0;
        }, 3000);
    }

    // Animate supply chain flow effect
    const cards = document.querySelectorAll('.result-card');
    cards.forEach((card, index) => {
        setTimeout(() => {
            card.style.opacity = 1;
            card.classList.add('flow');
        }, 500 * index); // Staggered animation for multiple cards
    });
});
