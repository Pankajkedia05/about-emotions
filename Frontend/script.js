const video = document.getElementById("video");
const canvas = document.getElementById("canvas");
const resultText = document.getElementById("result");

// Access webcam
navigator.mediaDevices.getUserMedia({ video: true })
    .then(stream => {
        video.srcObject = stream;
    })
    .catch(err => {
        alert("Webcam access denied!");
    });

function capture() {
    canvas.width = video.videoWidth;
    canvas.height = video.videoHeight;

    const ctx = canvas.getContext("2d");
    ctx.drawImage(video, 0, 0);

    const imageData = canvas.toDataURL("image/jpeg");

    fetch("http://127.0.0.1:5000/predict", {
        method: "POST",
        headers: {
            "Content-Type": "application/json"
        },
        body: JSON.stringify({ image: imageData })
    })
    .then(res => res.json())
    .then(data => {
        if (data.error) {
            resultText.innerText = "Error: " + data.error;
        } else {
            resultText.innerText =
                `Emotion: ${data.emotion} (${data.confidence})`;
        }
    })
    .catch(err => {
        resultText.innerText = "Server error!";
    });
}
