/**
 * Draw Road Network
 */
function drawRoadnet() {
    if (simulatorContainer) {
        simulatorContainer.destroy(true);
    }
    app.stage.removeChildren();
    viewport = new Viewport.Viewport({
        screenWidth: renderer.screen.width,
        screenHeight: renderer.screen.height,
        interaction: app.renderer.plugins.interaction
    });
    viewport
        .drag()
        .pinch()
        .wheel()
        .decelerate();
    app.stage.addChild(viewport);
    simulatorContainer = new Container();
    viewport.addChild(simulatorContainer);

    roadnet = simulation.static;
    nodes = [];
    edges = [];

    for (let i = 0, len = roadnet.nodes.length;i < len;++i) {
        node = roadnet.nodes[i];
        node.point = new Point(transCoord(node.point));
        nodes[node.id] = node;
    }

    for (let i = 0, len = roadnet.edges.length;i < len;++i) {
        edge = roadnet.edges[i];
        edge.from = nodes[edge.from];
        edge.to = nodes[edge.to];
        for (let j = 0, len = edge.points.length;j < len;++j) {
            edge.points[j] = new Point(transCoord(edge.points[j]));
        }
        edges[edge.id] = edge;
    }

    /**
     * Draw Map, as outlines only, in three layers:
     *  1. outlineG: the outline of each intersection;
     *  2. surfaceG: the road surface, in the background color. It hides the part of
     *     the intersection outline that runs across the end of each road, so only
     *     the corners stay visible;
     *  3. lineG: curbs, center lines, lane dashes and stop lines.
     * Layers 1 and 3 are drawn by mapLines, which redraws them when the zoom changes.
     */
    trafficLights.build(logs);
    trafficLights.createContainers();

    let outlineG = new Graphics();
    let surfaceG = new Graphics();
    let lineG = new Graphics();
    simulatorContainer.addChild(outlineG);
    simulatorContainer.addChild(surfaceG);
    simulatorContainer.addChild(lineG);
    mapLines.reset(outlineG, lineG);
    let hoverContainer = null;
    if (debugMode) {
        hoverContainer = new Container();
        simulatorContainer.addChild(hoverContainer);
    }

    // A road with a road in the opposite direction gets a center line, not a curb, on its inner side.
    let directions = new Set();
    for (let edgeId in edges) {
        directions.add(edges[edgeId].from.id + "|" + edges[edgeId].to.id);
    }

    for (let nodeId in nodes) {
        if (!nodes[nodeId].virtual) {
            drawNode(nodes[nodeId], surfaceG, hoverContainer);
        }
    }
    for (let edgeId in edges) {
        let edge = edges[edgeId];
        let twoWay = directions.has(edge.to.id + "|" + edge.from.id);
        drawEdge(edge, surfaceG, twoWay, hoverContainer);
    }
    mapLines.render(viewport.scale.x);
    let bounds = simulatorContainer.getBounds();
    simulatorContainer.pivot.set(bounds.x + bounds.width / 2, bounds.y + bounds.height / 2);
    simulatorContainer.position.set(renderer.width / 2, renderer.height / 2);

    /**
     * Settings for Cars
     */
    TURN_SIGNAL_LENGTH = CAR_LENGTH;
    TURN_SIGNAL_WIDTH  = CAR_WIDTH / 2;

    var carG = new Graphics();
    carG.lineStyle(0);
    carG.beginFill(0xFFFFFF, 0.8);
    carG.drawRect(0, 0, CAR_LENGTH, CAR_WIDTH);

    let carTexture = renderer.generateTexture(carG);

    let signalG = new Graphics();
    signalG.beginFill(TURN_SIGNAL_COLOR, 0.7).drawRect(0,0, TURN_SIGNAL_LENGTH, TURN_SIGNAL_WIDTH)
           .drawRect(0, 3 * CAR_WIDTH - TURN_SIGNAL_WIDTH, TURN_SIGNAL_LENGTH, TURN_SIGNAL_WIDTH).endFill();
    let turnSignalTexture = renderer.generateTexture(signalG);

    let signalLeft = new Texture(turnSignalTexture, new Rectangle(0, 0, TURN_SIGNAL_LENGTH, CAR_WIDTH));
    let signalStraight = new Texture(turnSignalTexture, new Rectangle(0, CAR_WIDTH, TURN_SIGNAL_LENGTH, CAR_WIDTH));
    let signalRight = new Texture(turnSignalTexture, new Rectangle(0, CAR_WIDTH * 2, TURN_SIGNAL_LENGTH, CAR_WIDTH));
    turnSignalTextures = [signalLeft, signalStraight, signalRight];


    carPool = [];
    if (debugMode)
        carContainer = new Container();
    else
        carContainer = new ParticleContainer(NUM_CAR_POOL, {rotation: true, tint: true});


    turnSignalContainer = new ParticleContainer(NUM_CAR_POOL, {rotation: true, tint: true});
    simulatorContainer.addChild(carContainer);
    simulatorContainer.addChild(turnSignalContainer);
    for (let i = 0, len = NUM_CAR_POOL;i < len;++i) {
        //var car = Sprite.fromImage("images/car.png")
        let car = new Sprite(carTexture);
        let signal = new Sprite(turnSignalTextures[1]);
        car.anchor.set(1, 0.5);

        if (debugMode) {
            car.interactive = true;
            car.on('mouseover', function () {
                selectedDOM.innerText = car.name;
                car.alpha = 0.8;
            });
            car.on('mouseout', function () {
                // selectedDOM.innerText = "";
                car.alpha = 1;
            });
        }
        signal.anchor.set(1, 0.5);
        carPool.push([car, signal]);
    }
    // Lights and countdowns above the cars, so queues never hide them.
    simulatorContainer.addChild(trafficLights.dotContainer);
    simulatorContainer.addChild(trafficLights.arrowContainer);
    simulatorContainer.addChild(trafficLights.labelContainer);
    fl.drawOverlay();
    showCanvas();

    return true;
}

// Intersection: its outline is drawn below the surfaces at twice the curb width,
// and its surface on surfaceG. The surface covers the inner half of the outline,
// and the road surfaces cover it across each road, so only the corners stay visible.
function drawNode(node, surfaceG, hoverContainer) {
    let outline = node.outline;
    for (let i = 1; i < outline.length; i += 2) {
        outline[i] = -outline[i];  // to canvas coordinates (y grows downwards)
    }

    mapLines.addOutline(outline);

    surfaceG.lineStyle(0);
    surfaceG.beginFill(ROAD_SURFACE_COLOR);
    surfaceG.drawPolygon(outline);
    surfaceG.endFill();

    if (hoverContainer) addHoverArea(hoverContainer, outline, node.id);
}

// Road (one direction): surface on surfaceG; curbs, center line, lane dashes
// and stop line through mapLines; and one traffic light per lane at its end.
function drawEdge(edge, surfaceG, twoWay, hoverContainer) {
    let from = edge.from;
    let to = edge.to;
    let points = edge.points;

    let roadWidth = 0;
    edge.laneWidths.forEach(function(l) {
        roadWidth += l;
    });

    let pointA, pointAOffset, pointB, pointBOffset;
    let prevPointBOffset = null;
    let innerSide = [], outerSide = [];  // hover area, debug mode only

    for (let i = 1; i < points.length; ++i) {
        let first = i == 1;
        let last = i == points.length - 1;
        if (first) {
            pointA = points[0].moveAlongDirectTo(points[1], from.virtual ? 0 : from.width);
            pointAOffset = points[0].directTo(points[1]).rotate(ROTATE);
        } else {
            pointA = points[i-1];
            pointAOffset = prevPointBOffset;
        }
        if (last) {
            pointB = points[i].moveAlongDirectTo(points[i-1], to.virtual ? 0 : to.width);
            pointBOffset = points[i-1].directTo(points[i]).rotate(ROTATE);
        } else {
            pointB = points[i];
            pointBOffset = points[i-1].directTo(points[i+1]).rotate(ROTATE);
        }
        prevPointBOffset = pointBOffset;

        let pointA1 = pointA.moveAlong(pointAOffset, roadWidth);
        let pointB1 = pointB.moveAlong(pointBOffset, roadWidth);
        let forward = points[i-1].directTo(points[i]);

        // Road surface, reaching a little into the intersection at each end to
        // hide the intersection outline across the road.
        let surfA = pointA, surfA1 = pointA1, surfB = pointB, surfB1 = pointB1;
        if (first && !from.virtual) {
            surfA = pointA.moveAlong(forward, -ROAD_MOUTH_OVERLAP);
            surfA1 = pointA1.moveAlong(forward, -ROAD_MOUTH_OVERLAP);
        }
        if (last && !to.virtual) {
            surfB = pointB.moveAlong(forward, ROAD_MOUTH_OVERLAP);
            surfB1 = pointB1.moveAlong(forward, ROAD_MOUTH_OVERLAP);
        }
        surfaceG.lineStyle(0);
        surfaceG.beginFill(ROAD_SURFACE_COLOR);
        surfaceG.drawPolygon([surfA.x, surfA.y, surfB.x, surfB.y, surfB1.x, surfB1.y, surfA1.x, surfA1.y]);
        surfaceG.endFill();

        // Inner side: center line when the opposite direction exists, otherwise a curb.
        if (twoWay) {
            mapLines.addLine(pointA, pointB, CENTER_LINE_WIDTH, CENTER_LINE_COLOR);
        } else {
            mapLines.addLine(pointA, pointB, CURB_WIDTH, CURB_COLOR);
        }

        // Outer curb.
        mapLines.addLine(pointA1, pointB1, CURB_WIDTH, CURB_COLOR);

        // Dashes between lanes.
        let offset = 0;
        for (let lane = 0, len = edge.nLane - 1; lane < len; ++lane) {
            offset += edge.laneWidths[lane];
            mapLines.addLine(pointA.moveAlong(pointAOffset, offset), pointB.moveAlong(pointBOffset, offset),
                LANE_INNER_WIDTH, LANE_INNER_COLOR, true);
        }

        if (last && !to.virtual) {
            // Stop line across all lanes, just before the intersection.
            mapLines.addLine(pointB.moveAlong(forward, -STOP_LINE_SETBACK), pointB1.moveAlong(forward, -STOP_LINE_SETBACK),
                STOP_LINE_WIDTH, STOP_LINE_COLOR);

            // One traffic light per lane, at the lane's center.
            let laneStart = 0;
            for (let lane = 0; lane < edge.nLane; ++lane) {
                let laneWidth = edge.laneWidths[lane];
                let laneEnd = pointB.moveAlong(pointBOffset, laneStart + laneWidth / 2);
                trafficLights.addLane(edge.id, lane, laneEnd, forward, laneWidth);
                laneStart += laneWidth;
            }
        }

        innerSide.push(pointA, pointB);
        outerSide.push(pointA1, pointB1);
    }

    if (hoverContainer) {
        let coords = [];
        innerSide.concat(outerSide.reverse()).forEach(function(p) {
            coords.push(p.x, p.y);
        });
        addHoverArea(hoverContainer, coords, edge.id);
    }
}

// Debug mode: show the name of a road or intersection under the mouse, and highlight it.
function addHoverArea(container, coords, name) {
    let g = new Graphics();
    g.hitArea = new PIXI.Polygon(coords);
    g.interactive = true;
    g.on("mouseover", function () {
        selectedDOM.innerText = name;
        g.clear();
        g.beginFill(0x339af0, 0.15);
        g.drawPolygon(coords);
        g.endFill();
    });
    g.on("mouseout", function () {
        g.clear();
    });
    container.addChild(g);
}

/**
 * Lines of the map (intersection outlines, curbs, center lines, lane dashes, stop
 * lines). Their widths are in meters, so zoomed out they would get thinner than a
 * pixel and vanish: they are recorded once and redrawn whenever the zoom changes,
 * never thinner than MIN_LINE_PX on screen.
 */
let mapLines = {
    outlineG: null,
    lineG: null,
    outlines: [],   // intersection outlines: flat [x0, y0, x1, y1, ...]
    lines: [],      // {a, b, width, color, dashed}
    scale: 0,       // zoom of the last redraw

    reset: function(outlineG, lineG) {
        this.outlineG = outlineG;
        this.lineG = lineG;
        this.outlines = [];
        this.lines = [];
        this.scale = 0;
    },

    addOutline: function(coords) {
        this.outlines.push(coords);
    },

    addLine: function(a, b, width, color, dashed) {
        this.lines.push({a: a, b: b, width: width, color: color, dashed: !!dashed});
    },

    render: function(scale) {
        this.scale = scale;
        let minWidth = MIN_LINE_PX / scale;  // MIN_LINE_PX on screen, in meters

        this.outlineG.clear();
        // Twice the curb width: the surfaces cover the inner half.
        this.outlineG.lineStyle(2 * Math.max(CURB_WIDTH, minWidth), CURB_COLOR, 1);
        for (let i = 0; i < this.outlines.length; ++i) {
            this.outlineG.drawPolygon(this.outlines[i]);
        }

        // Zoomed far out, lane dashes would only be noise.
        let showDashes = LANE_DASH * scale >= MIN_DASH_PX;
        this.lineG.clear();
        for (let i = 0; i < this.lines.length; ++i) {
            let line = this.lines[i];
            if (line.dashed && !showDashes) continue;
            this.lineG.lineStyle(Math.max(line.width, minWidth), line.color, 1);
            if (line.dashed) {
                this.lineG.drawDashLine(line.a, line.b, LANE_DASH, LANE_GAP);
            } else {
                this.lineG.drawLine(line.a, line.b);
            }
        }
    },

    // Called every frame: redraw only when the zoom has changed by more than 5%.
    update: function() {
        if (!this.lineG || !viewport || this.lineG._destroyed) return;
        let scale = viewport.scale.x;
        if (Math.abs(scale - this.scale) > 0.05 * scale) this.render(scale);
    }
};
