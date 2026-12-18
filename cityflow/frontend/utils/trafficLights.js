/**
 * Traffic lights: for every lane that ends at an intersection, a red/green light
 * just before the stop line, followed by a number inside the intersection: the
 * countdown of replay steps left until that light changes. The light is the
 * lane's turn arrow when a raw roadnet file was given (see laneArrows), else a dot.
 *
 * The replay log holds only the color of each light at each step, so the
 * countdown is computed once, ahead of time, by reading the whole log backwards.
 * Near the end of the replay the countdown stops at the last step: what comes
 * after it is not in the log.
 */
let trafficLights = {
    lanes: {},        // edgeId -> [{dot (Sprite or arrow Graphics), isArrow, label, value}] for each lane
    status: {},       // edgeId -> [Uint8Array(totalStep)] per lane: char code of the light ('r', 'g', 'i')
    countdown: {},    // edgeId -> [Int32Array(totalStep)] per lane: steps until the light changes
    dotContainer: null,
    arrowContainer: null,
    labelContainer: null,
    dotTexture: null,
    showLabels: true,

    // Read every step of the replay log; call before drawing the road network.
    build: function(logs) {
        let total = logs.length;
        this.lanes = {};
        this.status = {};
        this.countdown = {};

        for (let step = 0; step < total; ++step) {
            let tlPart = logs[step].split(';')[1];
            if (!tlPart) continue;
            let items = tlPart.split(',');
            for (let i = 0; i < items.length; ++i) {
                let parts = items[i].split(' ');
                if (!parts[0]) continue;
                let byLane = this.status[parts[0]];
                if (!byLane) byLane = this.status[parts[0]] = [];
                for (let lane = 0; lane < parts.length - 1; ++lane) {
                    if (!byLane[lane]) byLane[lane] = new Uint8Array(total);
                    byLane[lane][step] = parts[lane + 1].charCodeAt(0);
                }
            }
        }

        let laneCount = 0;
        for (let edgeId in this.status) {
            this.countdown[edgeId] = this.status[edgeId].map(function(status) {
                let left = new Int32Array(total);
                left[total - 1] = 1;
                for (let step = total - 2; step >= 0; --step) {
                    left[step] = status[step] == status[step + 1] ? left[step + 1] + 1 : 1;
                }
                return left;
            });
            laneCount += this.status[edgeId].length;
        }
        this.showLabels = laneCount <= LIGHT_LABEL_MAX;
    },

    // Containers for the lights (dots or arrows) and countdowns; add them above
    // the cars so queues never hide them.
    createContainers: function() {
        this.dotContainer = new ParticleContainer(MAX_TRAFFIC_LIGHT_NUM, {tint: true});
        this.arrowContainer = new Container();
        this.labelContainer = new Container();

        let size = 32;
        let g = new Graphics();
        g.beginFill(0xFFFFFF);
        g.lineStyle(3, 0xFFFFFF);
        g.drawCircle(size / 2, size / 2, size / 2 - 2);
        g.endFill();
        this.dotTexture = renderer.generateTexture(g);
    },

    // One lane of an incoming road. `endPoint` is the end of the lane's center
    // line at the intersection, `forward` the unit direction into the intersection.
    // The light is the lane's turn arrow when a raw roadnet gives it, else a round dot.
    addLane: function(edgeId, lane, endPoint, forward, laneWidth) {
        let arrow = laneArrows.create(edgeId, lane, endPoint, forward, laneWidth);
        let dot;
        if (arrow) {
            dot = arrow;
            this.arrowContainer.addChild(arrow);
        } else {
            dot = new Sprite(this.dotTexture);
            dot.anchor.set(0.5, 0.5);
            let scale = 2 * LIGHT_RADIUS / this.dotTexture.width;
            dot.scale.set(scale, scale);
            let dotPos = endPoint.moveAlong(forward, -LIGHT_SETBACK);
            dot.position.set(dotPos.x, dotPos.y);
            this.dotContainer.addChild(dot);
        }
        dot.tint = LIGHT_RED;

        let label = null;
        if (this.showLabels) {
            // A large font scaled down stays sharp when zooming in.
            label = new PIXI.Text("", {
                fontFamily: "Arial", fontSize: 40, fontWeight: "bold",
                fill: 0x212529, stroke: 0xffffff, strokeThickness: 8
            });
            label.anchor.set(0.5, 0.5);
            let labelScale = LIGHT_LABEL_HEIGHT / 40;
            label.scale.set(labelScale, labelScale);
            let labelPos = endPoint.moveAlong(forward, LIGHT_LABEL_INSET);
            label.position.set(labelPos.x, labelPos.y);
            this.labelContainer.addChild(label);
        }

        if (!this.lanes[edgeId]) this.lanes[edgeId] = [];
        this.lanes[edgeId][lane] = {dot: dot, isArrow: !!arrow, label: label, value: null};
    },

    update: function(step) {
        for (let edgeId in this.lanes) {
            let status = this.status[edgeId];
            let countdown = this.countdown[edgeId];
            let lanes = this.lanes[edgeId];
            for (let lane = 0; lane < lanes.length; ++lane) {
                let light = lanes[lane];
                if (!light) continue;
                let code = status && status[lane] ? status[lane][step] : 0;
                // 'i' (no light for this lane) and lanes missing from the log: dots
                // and countdowns are hidden, arrows stay as gray road markings.
                let visible = code != 0 && code != 105;  // 105 == 'i'
                light.dot.alpha = visible || light.isArrow ? 1 : 0;
                light.dot.tint = _statusToColor(String.fromCharCode(code));
                if (light.label) {
                    let value = visible ? String(countdown[lane][step]) : "";
                    if (value !== light.value) {  // re-rendering text is costly: only when it changes
                        light.value = value;
                        light.label.text = value;
                    }
                }
            }
        }
    }
};
