/**
 * PIXI application and canvas visibility
 */
function initCanvas() {
    app = new Application({
        width: nodeCanvas.offsetWidth,
        height: nodeCanvas.offsetHeight,
        transparent: false,
        backgroundColor: BACKGROUND_COLOR
    });

    nodeCanvas.appendChild(app.view);
    app.view.classList.add("d-none");

    renderer = app.renderer;
    renderer.interactive = true;
    renderer.autoResize = true;

    resizeCanvas();
    app.ticker.add(run);
    app.ticker.add(function() { mapLines.update(); });  // keep map lines visible at every zoom

    // Browser zoom (Ctrl + / Ctrl -) and window resizes change the size of the
    // canvas area in CSS pixels: follow it, or the map stays at its old size.
    window.addEventListener("resize", resizeCanvas);
    if (window.ResizeObserver) {
        new ResizeObserver(resizeCanvas).observe(nodeCanvas);
    }
}

function resizeCanvas() {
    let width = nodeCanvas.clientWidth;
    let height = nodeCanvas.clientHeight;
    if (!width || !height) return;
    if (renderer.screen.width == width && renderer.screen.height == height) return;
    renderer.resize(width, height);
    if (viewport) viewport.resize(width, height);
}

function showCanvas() {
    document.getElementById("spinner").classList.add("d-none");
    app.view.classList.remove("d-none");
}

function hideCanvas() {
    document.getElementById("spinner").classList.remove("d-none");
    app.view.classList.add("d-none");
}
