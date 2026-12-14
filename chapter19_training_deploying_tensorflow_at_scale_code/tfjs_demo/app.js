"use strict";

const fileInput = document.getElementById("file");
const preview = document.getElementById("preview");
const status = document.getElementById("status");
const result = document.getElementById("result");
let classifier = null;

async function loadModel() {
  try {
    classifier = await mobilenet.load();
    status.textContent = "Model ready. Choose an image.";
  } catch (error) {
    status.textContent = `Could not load model: ${error.message}`;
  }
}

fileInput.addEventListener("change", async (event) => {
  const file = event.target.files && event.target.files[0];
  if (!file) return;
  if (!classifier) {
    status.textContent = "Model is still loading. Try again in a moment.";
    return;
  }
  const objectUrl = URL.createObjectURL(file);
  preview.onload = async () => {
    try {
      status.textContent = "Classifying image…";
      const predictions = await classifier.classify(preview, 5);
      result.textContent = predictions.map((item) =>
        `${item.className}: ${(item.probability * 100).toFixed(1)}%`
      ).join("\n");
      status.textContent = "Done. Inference ran in the browser.";
    } catch (error) {
      status.textContent = `Inference failed: ${error.message}`;
    } finally {
      URL.revokeObjectURL(objectUrl);
    }
  };
  preview.src = objectUrl;
});

loadModel();
