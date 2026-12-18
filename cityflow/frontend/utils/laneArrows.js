/**
 * Lane arrows: the turns allowed from each lane. Three base arrows (left,
 * straight, right) and any combination of them (left + straight,
 * straight + right, left + right, all three).
 *
 * The replay roadnet has no turn information, so the arrows come from the raw
 * roadnet.json given to the simulator (optional "Raw Roadnet File"): each of its
 * roadLinks has a type (turn_left / go_straight / turn_right) and the lanes it
 * starts from. With that file, trafficLights shows each light as its lane's arrow,
 * colored red/green; without it, as a round dot.
 */
let laneArrows = {
    enabled: false,
    turns: {},        // roadId -> [Set of "turn_left" | "go_straight" | "turn_right"] per lane

    // `text`: content of the raw roadnet.json, or null when no file was given.
    init: function(text) {
        this.enabled = false;
        this.turns = {};
        if (!text) return;
        let raw;
        try {
            raw = JSON.parse(text);
        } catch (e) {
            showError("Raw Roadnet is not valid JSON: round lights instead of arrows");
            return;
        }
        let intersections = raw.intersections || [];
        for (let i = 0; i < intersections.length; ++i) {
            let roadLinks = intersections[i].roadLinks || [];
            for (let j = 0; j < roadLinks.length; ++j) {
                let link = roadLinks[j];
                let byLane = this.turns[link.startRoad];
                if (!byLane) byLane = this.turns[link.startRoad] = [];
                (link.laneLinks || []).forEach(function(laneLink) {
                    let lane = laneLink.startLaneIndex;
                    if (!byLane[lane]) byLane[lane] = new Set();
                    byLane[lane].add(link.type);
                });
            }
        }
        this.enabled = true;
    },

    // The arrow of one lane of an incoming road, drawn in white so that its
    // `tint` gives its color; null when the lane has no known turn.
    // `endPoint` is the end of the lane's center line at the intersection,
    // `forward` the unit direction into the intersection.
    create: function(edgeId, lane, endPoint, forward, laneWidth) {
        if (!this.enabled || !this.turns[edgeId] || !this.turns[edgeId][lane]) return null;
        let turns = this.turns[edgeId][lane];
        let left = turns.has("turn_left");
        let straight = turns.has("go_straight");
        let right = turns.has("turn_right");
        if (!left && !straight && !right) return null;

        // Arrow in its own frame: x along the lane (towards the intersection),
        // y across it (+y to the right). Lane 0 is next to the center line, so in
        // right-hand traffic "right" is the direction of growing lane offsets.
        let k = Math.min(1, laneWidth / 4);  // drawn for a 4 m lane, smaller on narrower lanes
        let rightDir = forward.rotate(ROTATE);
        let half = ARROW_LENGTH / 2;
        let center = endPoint.moveAlong(forward, -(ARROW_SETBACK + half * k));
        let toWorld = function(x, y) {
            return center.moveAlong(forward, x * k).moveAlong(rightDir, y * k);
        };
        let headLength = 1.0, headWidth = 0.7, turnReach = 1.5;  // for a 4 m lane

        let g = new Graphics();
        let lineWidth = ARROW_LINE_WIDTH * k;

        // Shaft: always from the tail to the branching point.
        g.lineStyle(lineWidth, 0xFFFFFF, 1);
        this._polyline(g, [toWorld(-half, 0), toWorld(0, 0)]);

        if (straight) {
            g.lineStyle(lineWidth, 0xFFFFFF, 1);
            this._polyline(g, [toWorld(0, 0), toWorld(half - headLength, 0)]);
            this._head(g, toWorld(half, 0), forward, headLength * k, headWidth * k);
        }
        let self = this;
        [[left, -1], [right, 1]].forEach(function(turn) {
            if (!turn[0]) return;
            let side = turn[1];
            let tipY = side * turnReach;
            let sideDir = side > 0 ? rightDir : rightDir.rotate(180);
            // Bend out of the shaft, then run sideways to the head.
            g.lineStyle(lineWidth, 0xFFFFFF, 1);
            self._polyline(g, [
                toWorld(0, 0), toWorld(0.45, side * 0.1), toWorld(0.85, side * 0.4),
                toWorld(0.95, tipY - side * headLength)
            ]);
            self._head(g, toWorld(0.95, tipY), sideDir, headLength * k, headWidth * k);
        });
        return g;
    },

    _polyline: function(g, points) {
        g.moveTo(points[0].x, points[0].y);
        for (let i = 1; i < points.length; ++i) g.lineTo(points[i].x, points[i].y);
    },

    // Filled triangle with its tip at `tip`, pointing along `direction`.
    _head: function(g, tip, direction, length, width) {
        let base = tip.moveAlong(direction, -length);
        let across = direction.rotate(90);
        let a = base.moveAlong(across, width);
        let b = base.moveAlong(across, -width);
        g.lineStyle(0);
        g.beginFill(0xFFFFFF, 1);
        g.drawPolygon([tip.x, tip.y, a.x, a.y, b.x, b.y]);
        g.endFill();
    }
};
