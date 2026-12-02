document.getElementById("uploadForm").addEventListener("submit", function (e) {
  e.preventDefault();

  const file = document.getElementById("modelFile").files[0];
  if (!file) {
    alert("Please select a model file");
    return;
  }

  const formData = new FormData();
  formData.append("file", file);

  fetch("http://127.0.0.1:5000/upload_model", {
    method: "POST",
    body: formData
  })
    .then(res => res.json())
    .then(data => {
      const result = document.getElementById("result");
      if (data.error) {
        result.innerHTML = `<p style="color:red">${data.error}</p>`;
      } else {
        result.innerHTML = `
          <p><strong>Watermark Correlation:</strong> ${data.watermark_correlation.toFixed(4)}</p>
          <p><strong>Authenticated:</strong> ${data.authenticated ? "✅ Yes" : "❌ No"}</p>
          <p><strong>Ownership Valid:</strong> ${data.ownership_valid ? "✅ Yes" : "❌ No"}</p>
        `;
      }
    })
    .catch(err => alert("Upload failed: " + err));
});