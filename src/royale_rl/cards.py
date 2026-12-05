"""Card specifications and default decks for the Clash Royale arena simulator."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum


class CardType(str, Enum):
    TROOP = "troop"
    SPELL = "spell"
    BUILDING = "building"


class TargetPreference(str, Enum):
    ANY = "any"
    BUILDINGS = "buildings"


@dataclass(frozen=True)
class CardSpec:
    """Immutable statistics for a Clash Royale-inspired card."""

    id: str
    name: str
    elixir: int
    card_type: CardType
    hp: float = 0.0
    damage: float = 0.0
    hit_speed: float = 1.0  # seconds between attacks
    move_speed: float = 0.0  # tiles per second
    attack_range: float = 1.0  # tiles
    count: int = 1
    splash_radius: float = 0.0  # tiles (0 = single target)
    target_pref: TargetPreference = TargetPreference.ANY
    lifetime: float = 0.0  # seconds for buildings (0 = permanent until killed)


CARD_REGISTRY: dict[str, CardSpec] = {
    "knight": CardSpec(
        id="knight",
        name="Knight",
        elixir=3,
        card_type=CardType.TROOP,
        hp=1452.0,
        damage=167.0,
        hit_speed=1.2,
        move_speed=1.5,
        attack_range=1.2,
    ),
    "archers": CardSpec(
        id="archers",
        name="Archers",
        elixir=3,
        card_type=CardType.TROOP,
        hp=252.0,
        damage=89.0,
        hit_speed=0.9,
        move_speed=1.5,
        attack_range=5.0,
        count=2,
    ),
    "giant": CardSpec(
        id="giant",
        name="Giant",
        elixir=5,
        card_type=CardType.TROOP,
        hp=3275.0,
        damage=211.0,
        hit_speed=1.5,
        move_speed=1.0,
        attack_range=1.2,
        target_pref=TargetPreference.BUILDINGS,
    ),
    "musketeer": CardSpec(
        id="musketeer",
        name="Musketeer",
        elixir=4,
        card_type=CardType.TROOP,
        hp=598.0,
        damage=181.0,
        hit_speed=1.0,
        move_speed=1.5,
        attack_range=6.0,
    ),
    "hog_rider": CardSpec(
        id="hog_rider",
        name="Hog Rider",
        elixir=4,
        card_type=CardType.TROOP,
        hp=1408.0,
        damage=264.0,
        hit_speed=1.6,
        move_speed=2.4,
        attack_range=1.0,
        target_pref=TargetPreference.BUILDINGS,
    ),
    "skeletons": CardSpec(
        id="skeletons",
        name="Skeletons",
        elixir=1,
        card_type=CardType.TROOP,
        hp=67.0,
        damage=67.0,
        hit_speed=1.0,
        move_speed=2.0,
        attack_range=0.8,
        count=3,
    ),
    "fireball": CardSpec(
        id="fireball",
        name="Fireball",
        elixir=4,
        card_type=CardType.SPELL,
        damage=572.0,
        splash_radius=2.5,
    ),
    "zap": CardSpec(
        id="zap",
        name="Zap",
        elixir=2,
        card_type=CardType.SPELL,
        damage=159.0,
        splash_radius=2.5,
    ),
    "cannon": CardSpec(
        id="cannon",
        name="Cannon",
        elixir=3,
        card_type=CardType.BUILDING,
        hp=742.0,
        damage=175.0,
        hit_speed=0.9,
        move_speed=0.0,
        attack_range=5.5,
        lifetime=30.0,
    ),
    "valkyrie": CardSpec(
        id="valkyrie",
        name="Valkyrie",
        elixir=4,
        card_type=CardType.TROOP,
        hp=1654.0,
        damage=221.0,
        hit_speed=1.5,
        move_speed=1.5,
        attack_range=1.2,
        splash_radius=1.5,
    ),
}

DEFAULT_DECK: tuple[str, ...] = (
    "knight",
    "archers",
    "giant",
    "musketeer",
    "hog_rider",
    "skeletons",
    "fireball",
    "zap",
)

CONTROL_DECK: tuple[str, ...] = (
    "valkyrie",
    "archers",
    "musketeer",
    "hog_rider",
    "skeletons",
    "cannon",
    "fireball",
    "zap",
)
