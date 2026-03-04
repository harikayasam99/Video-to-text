const form = document.getElementById("uploadForm");
const resultBox = document.getElementById("result");
const summaryText = document.getElementById("summaryText");

form.addEventListener("submit", async (e) => {
  e.preventDefault();

  const video = document.getElementById("video").files[0];
  const lang = document.getElementById("lang").value;

  if (!video) {
    alert("Please upload a video");
    return;
  }

  summaryText.innerText = "⏳ Processing video...";
  resultBox.style.display = "block";

  const formData = new FormData();
  formData.append("video", video);

  try {
    const res = await fetch(`/summarize?lang=${lang}`, {
      method: "POST",
      body: formData
    });

    const data = await res.json();
    summaryText.innerText = data.summary || "No summary generated.";
  } catch (err) {
    summaryText.innerText = "❌ Error processing video.";
  }
});
