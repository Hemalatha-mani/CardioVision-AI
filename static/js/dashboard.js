
async function checkBackend() {
    const status = document.getElementById("backend-status");

    try {
        const response = await fetch("/api/health");
        const data = await response.json();

        status.textContent =
            response.ok && data.backend === "running" && data.model_file
                ? "Connected"
                : "Unavailable";

    } catch (error) {
        status.textContent = "Offline";
    }
}


// Load actual patient count from PostgreSQL
async function loadPatientCount() {
    const countElement = document.getElementById("patient-count");

    try {
        const response = await fetch("/api/patients");
        const data = await response.json();

        if (response.ok && data.success) {
            countElement.textContent = data.patients.length;
        } else {
            countElement.textContent = "—";
        }

    } catch (error) {
        countElement.textContent = "—";
        console.error("Could not load patient count:", error);
    }
}


// Run dashboard functions
document.addEventListener("DOMContentLoaded", () => {
    checkBackend();
    loadPatientCount();
});

