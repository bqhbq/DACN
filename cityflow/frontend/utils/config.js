/**
 * Rendering constants (colors, sizes, pool limits)
 */
id = Math.random().toString(36).substring(2, 15);

// Roads are drawn as outlines only: the road surface has the background color.
// Widths and lengths are in roadnet units (meters).
BACKGROUND_COLOR = 0xffffff;
ROAD_SURFACE_COLOR = BACKGROUND_COLOR;
ROAD_MOUTH_OVERLAP = 1;       // road surface reaches this far into the intersection, hiding its outline there
CURB_COLOR = 0x343a40;        // outer edge of the road and corners of intersections
CURB_WIDTH = 0.8;
CENTER_LINE_COLOR = 0x495057; // line between the two directions of a road
CENTER_LINE_WIDTH = 0.4;
LANE_INNER_COLOR = 0x868e96;  // dashed line between lanes of the same direction
LANE_INNER_WIDTH = 0.3;
LANE_DASH = 4;
LANE_GAP = 5;
STOP_LINE_COLOR = 0x343a40;
STOP_LINE_WIDTH = 0.5;
STOP_LINE_SETBACK = 0.6;      // stop line distance before the intersection
MIN_LINE_PX = 1;              // no line gets thinner than this on screen, whatever the zoom
MIN_DASH_PX = 3;              // lane dashes are hidden when a dash would be shorter than this on screen
MAX_TRAFFIC_LIGHT_NUM = 100000;
ROTATE = 90;

// Traffic lights: one dot per lane, in the lane just before the stop line, and
// after it a countdown (replay steps until the light changes) inside the intersection.
LIGHT_RADIUS = 1.1;
LIGHT_SETBACK = STOP_LINE_SETBACK + LIGHT_RADIUS + 0.3;  // dot center distance before the end of the road
LIGHT_LABEL_INSET = 2.6;      // countdown center distance past the end of the road
LIGHT_LABEL_HEIGHT = 2.2;     // countdown text height
LIGHT_LABEL_MAX = 3000;       // above this many lanes with lights, countdowns are not drawn

// Lane arrows (only with a raw roadnet file): they replace the round lights,
// colored red/green the same way, and show the turns allowed from each lane.
// Sizes for a 4 m lane; narrower lanes get smaller arrows.
ARROW_LENGTH = 4.4;
ARROW_LINE_WIDTH = 0.5;
ARROW_SETBACK = STOP_LINE_SETBACK + 0.4;  // arrow head distance before the end of the road

CAR_LENGTH = 5;
CAR_WIDTH = 2;
CAR_COLOR = 0xe8bed4;

CAR_COLORS = [0xf2bfd7, // pink
            0xb7ebe4,   // cyan
            0xdbebb7,   // blue
            0xf5ddb5, 
            0xd4b5f5];
CAR_COLORS_NUM = CAR_COLORS.length;

NUM_CAR_POOL = 150000;

LIGHT_RED = 0xe03131;
LIGHT_GREEN = 0x2f9e44;

TURN_SIGNAL_COLOR = 0xFFFFFF;
TURN_SIGNAL_WIDTH   = 1;
TURN_SIGNAL_LENGTH  = 5;
