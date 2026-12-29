const buttons = document.querySelectorAll("[data-index]");
for (const button of buttons) {
  button.addEventListener("click", () => {
    for (const item of buttons) item.classList.toggle("active", item === button);
    for (const frame of document.querySelectorAll(".frame")) {
      frame.style.display = frame.classList.contains("f" + button.dataset.index) ? "block" : "none";
    }
  });
}
