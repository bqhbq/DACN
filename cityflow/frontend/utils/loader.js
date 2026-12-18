/**
 * Upload files
 */
let ready = false;

let roadnetData = [];
let replayData = [];
let chartData = [];
let flData = [];
let rawRoadnetData = [];

function handleChooseFile(v, label_dom) {
    return function(evt) {
        let file = evt.target.files[0];
        label_dom.innerText = file.name;
    }
}

function uploadFile(v, file, callback) {
    let reader = new FileReader();
    reader.onerror = function() {
        showError("Could not read " + file.name);
        setLoading(false);
    };
    reader.onload = function (e) {
        v[0] = e.target.result;
        callback();
    };
    try {
        reader.readAsText(file);
    } catch (e) {
        showError("Could not read " + (file ? file.name : "file") + ": " + e.message);
        setLoading(false);
    }
}

function start() {
    if (loading) return;
    clearErrors();
    let missing = [];
    if (!RoadnetFileDom.files.length) missing.push("Replay Roadnet");
    if (!ReplayFileDom.files.length) missing.push("Replay File");
    if (missing.length) {
        showError("Choose the required file" + (missing.length > 1 ? "s" : "") + ": " + missing.join(", "));
        return;
    }
    ready = false;  // stop drawing the previous replay while the new one loads
    setLoading(true);
    uploadFile(roadnetData, RoadnetFileDom.files[0], function(){
    uploadFile(replayData, ReplayFileDom.files[0], function(){
        let after_update = function() {
            ready = false;
            document.getElementById("guide").classList.add("d-none");
            hideCanvas();
            try {
                simulation = JSON.parse(roadnetData[0]);
            } catch (e) {
                showError("Replay Roadnet is not valid JSON: " + e.message);
                setLoading(false);
                return;
            }
            try {
                logs = replayData[0].split('\n');
                logs.pop();
            } catch (e) {
                showError("Could not read the Replay File: " + e.message);
                setLoading(false);
                return;
            }

            totalStep = logs.length;
            if (showChart) {
                try {
                    chartConainterDOM.classList.remove("d-none");
                    let chart_lines = chartData[0].split('\n');
                    chartLog = [];
                    for (let i = 0 ; i < totalStep ; ++i) {
                        step_data = chart_lines[i + 1].split(/[ \t]+/);
                        chartLog.push([]);
                        for (let j = 0; j < step_data.length; ++j) {
                            chartLog[i].push(parseFloat(step_data[j]));
                        }
                    }
                    chart.init(chart_lines[0], chartLog[0].length, totalStep);
                } catch (e) {
                    // The chart needs one line per replay step, after a title line.
                    showError("Chart File does not match the replay (needs a title line and " + totalStep + " data lines): chart off");
                    showChart = false;
                    chartConainterDOM.classList.add("d-none");
                }
            }else {
                chartConainterDOM.classList.add("d-none");
            }

            fl.init(FlFileDom.files.length ? flData[0] : null, totalStep);
            // Lane arrows only when a raw roadnet file was given.
            laneArrows.init(RawRoadnetFileDom.files.length ? rawRoadnetData[0] : null);

            controls.paused = false;
            cnt = 0;
            debugMode = document.getElementById("debug-mode").checked;
            setTimeout(function () {
                try {
                    drawRoadnet();
                } catch (e) {
                    showError("Drawing the road network failed: " + e.message);
                    setLoading(false);
                    return;
                }
                ready = true;
                setLoading(false);
            }, 200);
        };


        // Optional files are loaded in sequence: chart, then FL log, then raw roadnet.
        let load_raw_roadnet = function() {
            if (RawRoadnetFileDom.files.length) {
                uploadFile(rawRoadnetData, RawRoadnetFileDom.files[0], after_update);
            } else {
                after_update();
            }
        };
        let load_fl = function() {
            if (FlFileDom.files.length) {
                uploadFile(flData, FlFileDom.files[0], load_raw_roadnet);
            } else {
                load_raw_roadnet();
            }
        };

        if (ChartFileDom.value) {
            showChart = true;
            uploadFile(chartData, ChartFileDom.files[0], load_fl);
        } else {
            showChart = false;
            load_fl();
        }

    }); // replay callback
    }); // roadnet callback
}
