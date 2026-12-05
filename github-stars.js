// Show the repository star count next to the GitHub link.
// The count stays hidden if the GitHub API cannot be reached or rate-limits the visitor.
const stars = document.getElementById("github-stars");

if (stars) {
    fetch("https://api.github.com/repos/nerun/3L2Mark")
        .then(response => response.ok ? response.json() : Promise.reject(response.status))
        .then(repo => {
            if (Number.isInteger(repo.stargazers_count)) {
                stars.textContent = `★ ${repo.stargazers_count.toLocaleString("en")}`;
                stars.hidden = false;
            }
        })
        .catch(() => {});
}
