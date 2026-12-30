
const imageInput = document.getElementById("image");
const preview = document.getElementById("preview");
const dropArea = document.getElementById("drop-area");
const detectButton = document.getElementById("detect-btn");

function previewImage(file) {

    if (!file) return;

    const allowedTypes = ["image/jpeg", "image/png"];

    if (!allowedTypes.includes(file.type)) {
        alert("Please select JPG, JPEG or PNG image.");
        imageInput.value = "";
        preview.style.display = "none";
        return;
    }

    if (file.size > 10 * 1024 * 1024) {
        alert("Image size must be less than 10 MB.");
        imageInput.value = "";
        preview.style.display = "none";
        return;
    }

    const reader = new FileReader();

    reader.onload = function(event) {
        preview.src = event.target.result;
        preview.style.display = "block";
    };

    reader.readAsDataURL(file);
}

imageInput.addEventListener("change", function() {
    previewImage(this.files[0]);
});

dropArea.addEventListener("dragover", function(event) {
    event.preventDefault();
    dropArea.style.borderColor = "#27834c";
});

dropArea.addEventListener("dragleave", function() {
    dropArea.style.borderColor = "#8bc69d";
});

dropArea.addEventListener("drop", function(event) {

    event.preventDefault();

    dropArea.style.borderColor = "#8bc69d";

    const file = event.dataTransfer.files[0];

    if (file) {
        const dataTransfer = new DataTransfer();
        dataTransfer.items.add(file);
        imageInput.files = dataTransfer.files;

        previewImage(file);
    }

});

document.querySelector("form").addEventListener("submit", function() {

    if (detectButton) {
        detectButton.innerText = "Analyzing Image...";
        detectButton.disabled = true;
        detectButton.style.opacity = "0.7";
    }

});
