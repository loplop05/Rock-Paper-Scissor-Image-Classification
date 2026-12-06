const form = document.querySelector("#predictionForm");
const imageInput = document.querySelector("#imageInput");
const imagePreview = document.querySelector("#imagePreview");
const emptyState = document.querySelector("#emptyState");
const resultState = document.querySelector("#resultState");
const predictionClass = document.querySelector("#predictionClass");
const predictionConfidence = document.querySelector("#predictionConfidence");
const probabilityList = document.querySelector("#probabilityList");
const statusMessage = document.querySelector("#statusMessage");
let previewUrl = null;

const revealItems = document.querySelectorAll(".reveal");
if (window.matchMedia("(prefers-reduced-motion: no-preference)").matches && "IntersectionObserver" in window) {
  document.body.classList.add("motion-ready");
  const revealObserver = new IntersectionObserver((entries, observer) => {
    entries.forEach((entry) => {
      if (!entry.isIntersecting) return;
      entry.target.classList.add("is-visible");
      observer.unobserve(entry.target);
    });
  }, { threshold: 0.12 });
  revealItems.forEach((item) => revealObserver.observe(item));
}

function showStatus(message) {
  statusMessage.textContent = message;
}

function showPreview(file) {
  if (previewUrl) URL.revokeObjectURL(previewUrl);
  previewUrl = URL.createObjectURL(file);
  imagePreview.src = previewUrl;
  imagePreview.hidden = false;
}

function renderProbabilities(probabilities) {
  probabilityList.innerHTML = Object.entries(probabilities)
    .sort(([, first], [, second]) => second - first)
    .map(([name, value]) => `
      <div class="probability-row">
        <span>${name}</span>
        <span class="probability-track"><span class="probability-fill" style="width: ${value * 100}%"></span></span>
        <strong>${(value * 100).toFixed(1)}%</strong>
      </div>
    `)
    .join("");
}

imageInput.addEventListener("change", () => {
  const [file] = imageInput.files;
  if (!file) return;
  if (!file.type.startsWith("image/")) {
    imageInput.value = "";
    showStatus("Please choose a PNG or JPG image.");
    return;
  }
  showPreview(file);
  showStatus("");
});

form.addEventListener("submit", async (event) => {
  event.preventDefault();
  const [file] = imageInput.files;
  if (!file) {
    showStatus("Please choose an image first.");
    return;
  }

  showStatus("Classifying image…");
  const submitButton = form.querySelector("button[type='submit']");
  submitButton.disabled = true;

  try {
    const response = await fetch("/predict", {
      method: "POST",
      body: new FormData(form),
    });
    const result = await response.json();
    if (!response.ok) throw new Error(result.error || "Prediction failed.");

    emptyState.hidden = true;
    resultState.hidden = false;
    predictionClass.textContent = result.class;
    predictionConfidence.textContent = `${(result.confidence * 100).toFixed(1)}% confidence`;
    renderProbabilities(result.probabilities);
    showStatus("Prediction complete.");
  } catch (error) {
    showStatus(error.message);
  } finally {
    submitButton.disabled = false;
  }
});
