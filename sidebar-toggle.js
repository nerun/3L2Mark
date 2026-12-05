const sidebar = document.getElementById("sidebar");
const menuToggle = document.querySelector(".menu-toggle");

if (sidebar && menuToggle) {
    menuToggle.addEventListener("click", () => {
        const opened = sidebar.classList.toggle("open");
        menuToggle.setAttribute("aria-expanded", opened ? "true" : "false");
    });
}
