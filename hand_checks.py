import math

G = 9.81
WHEELBASE, RAKE, WHEEL_RADIUS = 1.357, math.radians(24), 0.300
BOTTOM, SPACING = (1.1591, 0.6578), 0.150
FRONT_UNSPRUNG = 22.0
RIDERS = {
    "one person": {"mass": 159 + 80, "height": 0.692, "front": 0.478},
    "two people and luggage": {"mass": 159 + 80 + 75 + 20, "height": 0.810, "front": 0.364},
}


def front_wheel(bike, braking=0.0):
    return bike["mass"] * G * (bike["front"] * WHEELBASE + braking * bike["height"]) / WHEELBASE


def lift_limit(bike):
    return (1 - bike["front"]) * WHEELBASE / bike["height"]


def fork_and_bearings(bike, braking=0.0):
    along, across = (-math.sin(RAKE), math.cos(RAKE)), (math.cos(RAKE), math.sin(RAKE))
    patch = (WHEELBASE - BOTTOM[0], -BOTTOM[1])
    axle = (patch[0], patch[1] + WHEEL_RADIUS)
    forces = [(patch, (-bike["mass"] * braking * G, front_wheel(bike, braking))), (axle, (FRONT_UNSPRUNG * braking * G, -FRONT_UNSPRUNG * G))]
    moment = sum(r[1] * f[0] - r[0] * f[1] for r, f in forces)
    axial = sum(f[0] * along[0] + f[1] * along[1] for _, f in forces)
    side = sum(f[0] * across[0] + f[1] * across[1] for _, f in forces)
    top = moment / SPACING
    return axial, abs(top), math.hypot(side - top, axial)


if __name__ == "__main__":
    for name, bike in RIDERS.items():
        print(f"{name}: the rear wheel lifts at {lift_limit(bike):.2f} g")
        for g in (0.0, min(1.01, lift_limit(bike))):
            axial, top, bottom = fork_and_bearings(bike, g)
            print(f"   braking {g:4.2f} g   front wheel {front_wheel(bike, g):6.0f} N   fork {axial:6.0f} N   upper bearing {top:6.0f} N   lower bearing {bottom:6.0f} N")
