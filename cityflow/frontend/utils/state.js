/**
 * Shared global state, PIXI aliases, DOM references
 */
var simulation, roadnet, steps;
var nodes = {};
var edges = {};
var logs;
var gettingLog = false;

let Application = PIXI.Application,
    Sprite = PIXI.Sprite,
    Graphics = PIXI.Graphics,
    Container = PIXI.Container,
    ParticleContainer = PIXI.particles.ParticleContainer,
    Texture = PIXI.Texture,
    Rectangle = PIXI.Rectangle
;

var controls = new function () {
    this.replaySpeedMax = 1;
    this.replaySpeedMin = 0.01;
    this.replaySpeed = 0.5;
    this.paused = false;
};


var app, viewport, renderer, simulatorContainer, carContainer;
var turnSignalContainer;
var carPool;

var cnt = 0;
var frameElapsed = 0;
var totalStep;

var nodeCarNum = document.getElementById("car-num");
var nodeProgressPercentage = document.getElementById("progress-percentage");
var progressBarDOM = document.getElementById("progress-bar");
var nodeTotalStep = document.getElementById("total-step-num");
var nodeCurrentStep = document.getElementById("current-step-num");
var nodeSelectedEntity = document.getElementById("selected-entity");

var SPEED = 3, SCALE_SPEED = 1.01;
var LEFT = 37, UP = 38, RIGHT = 39, DOWN = 40;
var MINUS = 189, EQUAL = 187, P = 80;
var LEFT_BRACKET = 219, RIGHT_BRACKET = 221; 
var ONE = 49, TWO = 50;
var SPACE = 32;

var keyDown = new Set();

var turnSignalTextures = [];

let pauseButton = document.getElementById("pause");
let nodeCanvas = document.getElementById("simulator-canvas");
let replayControlDom = document.getElementById("replay-control");
let replaySpeedDom = document.getElementById("replay-speed");

let loading = false;
let selectedDOM = document.getElementById("selected-entity");
let startButton = document.getElementById("start-btn");

/**
 * Error box: hidden until something goes wrong; "Clear" empties and hides it.
 */
let errorBoxDOM = document.getElementById("error-box");
let errorListDOM = document.getElementById("error-list");

function showError(msg) {
    let item = document.createElement("li");
    item.innerText = msg;
    errorListDOM.appendChild(item);
    errorBoxDOM.classList.remove("d-none");
    console.error(msg);
}

function clearErrors() {
    errorListDOM.innerHTML = "";
    errorBoxDOM.classList.add("d-none");
}

document.getElementById("error-close").addEventListener("click", clearErrors);

// While files load, the Start button is disabled and says so.
function setLoading(value) {
    loading = value;
    startButton.disabled = value;
    startButton.innerText = value ? "Loading…" : "Start";
}

let debugMode = false;
let chartLog;
let showChart = false;
let chartConainterDOM = document.getElementById("chart-container");

var statsFile = "";
var withRange = false;
var nodeStats, nodeRange;
