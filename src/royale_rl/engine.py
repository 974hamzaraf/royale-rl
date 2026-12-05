"""Deterministic, fast 2-lane Clash Royale arena simulator."""

from __future__ import annotations

import math
import random
from collections import deque
from dataclasses import dataclass, field
from enum import IntEnum
from typing import Iterable

from royale_rl.cards import CARD_REGISTRY, DEFAULT_DECK, CardSpec, CardType, TargetPreference


class Side(IntEnum):
    BLUE = 0  # Bottom player (y = 0..16)
    RED = 1   # Top player (y = 16..32)

    @property
    def opponent(self) -> Side:
        return Side.RED if self == Side.BLUE else Side.BLUE


@dataclass
class Tower:
    side: Side
    lane: int  # 0 = left princess, 1 = right princess, 2 = king
    x: float
    y: float
    hp: float
    max_hp: float
    damage: float
    attack_range: float
    hit_speed: float
    active: bool = True
    cooldown: float = 0.0

    @property
    def alive(self) -> bool:
        return self.hp > 0.0

    @property
    def is_king(self) -> bool:
        return self.lane == 2


@dataclass
class Unit:
    uid: int
    side: Side
    spec: CardSpec
    lane: int  # 0 = left, 1 = right
    x: float
    y: float
    hp: float
    max_hp: float
    cooldown: float = 0.0
    age: float = 0.0

    @property
    def alive(self) -> bool:
        return self.hp > 0.0

    @property
    def is_building(self) -> bool:
        return self.spec.card_type == CardType.BUILDING


@dataclass
class PlayerState:
    side: Side
    elixir: float
    hand: list[str]
    queue: deque[str]
    crowns: int = 0
    cards_played: int = 0
    elixir_spent: float = 0.0


@dataclass(frozen=True)
class MatchResult:
    winner: Side | None  # None = draw
    blue_crowns: int
    red_crowns: int
    elapsed_time: float
    blue_tower_hp: float
    red_tower_hp: float


class ArenaEngine:
    """Fast, deterministic 2-lane Clash Royale battle simulator.

    Arena coordinate system:
    - Width: 18 tiles (x in [0, 18]); left lane center at x=3.5, right lane center at x=14.5
    - Length: 32 tiles (y in [0, 32]); river at y=16.0
    - Blue side: y in [0, 16), Princess towers at (3.5, 6.5) and (14.5, 6.5), King at (9.0, 2.5)
    - Red side: y in (16, 32], Princess towers at (3.5, 25.5) and (14.5, 25.5), King at (9.0, 29.5)
    """

    ARENA_WIDTH = 18.0
    ARENA_HEIGHT = 32.0
    RIVER_Y = 16.0
    LEFT_LANE_X = 3.5
    RIGHT_LANE_X = 14.5

    MAX_ELIXIR = 10.0
    STARTING_ELIXIR = 5.0
    BASE_ELIXIR_RATE = 1.0 / 2.8  # ~0.357 elixir/sec
    DOUBLE_ELIXIR_TIME = 120.0
    REGULATION_TIME = 180.0
    OVERTIME_LIMIT = 240.0

    PRINCESS_HP = 2534.0
    PRINCESS_DAMAGE = 90.0
    PRINCESS_RANGE = 7.5
    PRINCESS_HIT_SPEED = 0.8

    KING_HP = 4008.0
    KING_DAMAGE = 109.0
    KING_RANGE = 7.0
    KING_HIT_SPEED = 1.0

    def __init__(
        self,
        blue_deck: Iterable[str] = DEFAULT_DECK,
        red_deck: Iterable[str] = DEFAULT_DECK,
        dt: float = 0.2,
        seed: int | None = None,
    ) -> None:
        self.blue_deck = tuple(blue_deck)
        self.red_deck = tuple(red_deck)
        self._validate_deck(self.blue_deck)
        self._validate_deck(self.red_deck)
        self.dt = dt
        self._rng = random.Random(seed)
        self.time: float = 0.0
        self.done: bool = False
        self.winner: Side | None = None
        self._next_uid: int = 1
        self.players: dict[Side, PlayerState] = {}
        self.towers: dict[Side, list[Tower]] = {}
        self.units: list[Unit] = []
        self.reset(seed=seed)

    @staticmethod
    def _validate_deck(deck: tuple[str, ...]) -> None:
        if len(deck) != 8:
            raise ValueError(f"Deck must contain exactly 8 cards, got {len(deck)}.")
        unknown = [c for c in deck if c not in CARD_REGISTRY]
        if unknown:
            raise ValueError(f"Unknown card(s) in deck: {unknown}")

    def reset(self, seed: int | None = None) -> None:
        if seed is not None:
            self._rng.seed(seed)

        self.time = 0.0
        self.done = False
        self.winner = None
        self._next_uid = 1
        self.units = []

        self.players = {
            Side.BLUE: self._init_player(Side.BLUE, self.blue_deck),
            Side.RED: self._init_player(Side.RED, self.red_deck),
        }
        self.towers = {
            Side.BLUE: self._init_towers(Side.BLUE),
            Side.RED: self._init_towers(Side.RED),
        }

    def _init_player(self, side: Side, deck: tuple[str, ...]) -> PlayerState:
        shuffled = list(deck)
        self._rng.shuffle(shuffled)
        return PlayerState(
            side=side,
            elixir=self.STARTING_ELIXIR,
            hand=shuffled[:4],
            queue=deque(shuffled[4:]),
        )

    def _init_towers(self, side: Side) -> list[Tower]:
        if side == Side.BLUE:
            princess_y, king_y = 6.5, 2.5
        else:
            princess_y, king_y = 25.5, 29.5
        return [
            Tower(
                side=side,
                lane=0,
                x=self.LEFT_LANE_X,
                y=princess_y,
                hp=self.PRINCESS_HP,
                max_hp=self.PRINCESS_HP,
                damage=self.PRINCESS_DAMAGE,
                attack_range=self.PRINCESS_RANGE,
                hit_speed=self.PRINCESS_HIT_SPEED,
                active=True,
            ),
            Tower(
                side=side,
                lane=1,
                x=self.RIGHT_LANE_X,
                y=princess_y,
                hp=self.PRINCESS_HP,
                max_hp=self.PRINCESS_HP,
                damage=self.PRINCESS_DAMAGE,
                attack_range=self.PRINCESS_RANGE,
                hit_speed=self.PRINCESS_HIT_SPEED,
                active=True,
            ),
            Tower(
                side=side,
                lane=2,
                x=9.0,
                y=king_y,
                hp=self.KING_HP,
                max_hp=self.KING_HP,
                damage=self.KING_DAMAGE,
                attack_range=self.KING_RANGE,
                hit_speed=self.KING_HIT_SPEED,
                active=False,
            ),
        ]

    @property
    def elixir_rate(self) -> float:
        return self.BASE_ELIXIR_RATE * (2.0 if self.time >= self.DOUBLE_ELIXIR_TIME else 1.0)

    def can_play(self, side: Side, hand_idx: int) -> bool:
        if self.done or not (0 <= hand_idx < 4):
            return False
        player = self.players[side]
        card = CARD_REGISTRY[player.hand[hand_idx]]
        return player.elixir >= card.elixir

    def play_card(self, side: Side, hand_idx: int, lane: int, depth: int = 1) -> bool:
        """Play a card from the player's 4-card hand.

        Args:
            side: Side.BLUE or Side.RED.
            hand_idx: Index in [0, 3] of the card in hand.
            lane: 0 (left) or 1 (right).
            depth: 0 (back/defensive) or 1 (bridge/offensive).

        Returns:
            True if the card was played, False if invalid or insufficient elixir.
        """
        if not self.can_play(side, hand_idx) or lane not in (0, 1):
            return False

        player = self.players[side]
        card_id = player.hand[hand_idx]
        spec = CARD_REGISTRY[card_id]

        player.elixir -= spec.elixir
        player.elixir_spent += spec.elixir
        player.cards_played += 1

        # Cycle card: played card goes to back of queue, front of queue replaces hand slot
        player.queue.append(card_id)
        player.hand[hand_idx] = player.queue.popleft()

        lane_x = self.LEFT_LANE_X if lane == 0 else self.RIGHT_LANE_X

        if spec.card_type == CardType.SPELL:
            self._cast_spell(side, spec, lane, depth)
        else:
            spawn_y = self._spawn_y(side, depth, spec.card_type == CardType.BUILDING)
            for i in range(spec.count):
                offset_x = (i - (spec.count - 1) / 2.0) * 0.6
                unit = Unit(
                    uid=self._next_uid,
                    side=side,
                    spec=spec,
                    lane=lane,
                    x=max(0.5, min(self.ARENA_WIDTH - 0.5, lane_x + offset_x)),
                    y=spawn_y,
                    hp=spec.hp,
                    max_hp=spec.hp,
                )
                self._next_uid += 1
                self.units.append(unit)
        return True

    def _spawn_y(self, side: Side, depth: int, is_building: bool) -> float:
        if is_building:
            return 10.5 if side == Side.BLUE else 21.5
        if side == Side.BLUE:
            return 8.5 if depth == 0 else 14.5
        return 23.5 if depth == 0 else 17.5

    def _cast_spell(self, side: Side, spec: CardSpec, lane: int, depth: int) -> None:
        enemy = side.opponent
        lane_x = self.LEFT_LANE_X if lane == 0 else self.RIGHT_LANE_X
        # Target enemy cluster in lane if available, otherwise enemy tower in lane
        enemy_units = [u for u in self.units if u.side == enemy and u.alive and u.lane == lane]
        if enemy_units:
            # Aim at the enemy unit closest to our side (depth=0) or farthest (depth=1)
            target = (
                min(enemy_units, key=lambda u: u.y if side == Side.BLUE else -u.y)
                if depth == 0
                else max(enemy_units, key=lambda u: u.y if side == Side.BLUE else -u.y)
            )
            tx, ty = target.x, target.y
        else:
            tower = self._primary_enemy_tower(side, lane)
            tx, ty = (tower.x, tower.y) if tower else (lane_x, self.RIVER_Y)

        for u in self.units:
            if u.side == enemy and u.alive and math.hypot(u.x - tx, u.y - ty) <= spec.splash_radius:
                u.hp -= spec.damage

        # Spells deal 30% reduced damage to crown towers (standard Clash Royale rule)
        tower_damage = spec.damage * 0.30
        for t in self.towers[enemy]:
            if t.alive and math.hypot(t.x - tx, t.y - ty) <= spec.splash_radius + 1.5:
                self._damage_tower(t, tower_damage)

    def _primary_enemy_tower(self, side: Side, lane: int) -> Tower | None:
        enemy_towers = self.towers[side.opponent]
        princess = enemy_towers[lane]
        if princess.alive:
            return princess
        king = enemy_towers[2]
        if king.alive:
            return king
        other = enemy_towers[1 - lane]
        return other if other.alive else None

    def _damage_tower(self, tower: Tower, amount: float) -> None:
        if not tower.alive:
            return
        tower.hp = max(0.0, tower.hp - amount)
        if tower.is_king:
            tower.active = True
        if not tower.alive:
            attacker = tower.side.opponent
            if tower.is_king:
                self.players[attacker].crowns = 3
            else:
                self.players[attacker].crowns += 1
                # Activating King Tower when a Princess Tower falls
                self.towers[tower.side][2].active = True

    def step(self, steps: int = 1) -> None:
        """Advance simulation by `steps` fixed ticks."""
        for _ in range(steps):
            if self.done:
                break
            self._tick()

    def _tick(self) -> None:
        self.time += self.dt

        # 1. Regenerate elixir
        gain = self.elixir_rate * self.dt
        for player in self.players.values():
            player.elixir = min(self.MAX_ELIXIR, player.elixir + gain)

        # 2. Building lifetime decay
        for u in self.units:
            if not u.alive:
                continue
            u.age += self.dt
            if u.is_building and u.spec.lifetime > 0.0:
                decay = (u.max_hp / u.spec.lifetime) * self.dt
                u.hp -= decay

        # 3. Units acquire targets, move, and attack
        for u in self.units:
            if not u.alive:
                continue
            u.cooldown = max(0.0, u.cooldown - self.dt)
            target_unit, target_tower = self._acquire_target(u)

            if target_unit is not None:
                dist = math.hypot(target_unit.x - u.x, target_unit.y - u.y)
                if dist <= u.spec.attack_range:
                    if u.cooldown <= 0.0:
                        self._unit_attack_unit(u, target_unit)
                        u.cooldown = u.spec.hit_speed
                else:
                    self._move_toward(u, target_unit.x, target_unit.y)
            elif target_tower is not None:
                dist = math.hypot(target_tower.x - u.x, target_tower.y - u.y)
                if dist <= u.spec.attack_range + 1.0:
                    if u.cooldown <= 0.0:
                        self._damage_tower(target_tower, u.spec.damage)
                        u.cooldown = u.spec.hit_speed
                else:
                    self._move_toward(u, target_tower.x, target_tower.y)

        # 4. Towers attack nearest enemy unit in range
        for side in (Side.BLUE, Side.RED):
            enemy = side.opponent
            for tower in self.towers[side]:
                if not tower.alive or not tower.active:
                    continue
                tower.cooldown = max(0.0, tower.cooldown - self.dt)
                if tower.cooldown > 0.0:
                    continue
                in_range = [
                    u
                    for u in self.units
                    if u.side == enemy
                    and u.alive
                    and math.hypot(u.x - tower.x, u.y - tower.y) <= tower.attack_range
                ]
                if in_range:
                    nearest = min(in_range, key=lambda u: math.hypot(u.x - tower.x, u.y - tower.y))
                    nearest.hp -= tower.damage
                    tower.cooldown = tower.hit_speed

        # 5. Prune dead units
        self.units = [u for u in self.units if u.alive]

        # 6. Check win/overtime conditions
        self._check_termination()

    def _acquire_target(self, u: Unit) -> tuple[Unit | None, Tower | None]:
        enemy = u.side.opponent
        aggro_radius = max(5.5, u.spec.attack_range + 1.0)

        candidates = [
            other
            for other in self.units
            if other.side == enemy
            and other.alive
            and (u.spec.target_pref == TargetPreference.ANY or other.is_building)
            and math.hypot(other.x - u.x, other.y - u.y) <= aggro_radius
        ]
        if candidates:
            nearest = min(candidates, key=lambda o: math.hypot(o.x - u.x, o.y - u.y))
            return nearest, None

        tower = self._primary_enemy_tower(u.side, u.lane)
        return None, tower

    def _unit_attack_unit(self, attacker: Unit, primary: Unit) -> None:
        if attacker.spec.splash_radius > 0.0:
            for other in self.units:
                if (
                    other.side == primary.side
                    and other.alive
                    and math.hypot(other.x - primary.x, other.y - primary.y)
                    <= attacker.spec.splash_radius
                ):
                    other.hp -= attacker.spec.damage
        else:
            primary.hp -= attacker.spec.damage

    def _move_toward(self, u: Unit, tx: float, ty: float) -> None:
        if u.spec.move_speed <= 0.0:
            return
        dx = tx - u.x
        dy = ty - u.y
        dist = math.hypot(dx, dy)
        if dist < 1e-6:
            return
        step_dist = min(dist, u.spec.move_speed * self.dt)
        u.x += (dx / dist) * step_dist
        u.y += (dy / dist) * step_dist

    def _check_termination(self) -> None:
        blue_king = self.towers[Side.BLUE][2]
        red_king = self.towers[Side.RED][2]

        if not red_king.alive:
            self.done = True
            self.winner = Side.BLUE
            return
        if not blue_king.alive:
            self.done = True
            self.winner = Side.RED
            return

        blue_crowns = self.players[Side.BLUE].crowns
        red_crowns = self.players[Side.RED].crowns

        if self.time >= self.REGULATION_TIME:
            if blue_crowns != red_crowns:
                self.done = True
                self.winner = Side.BLUE if blue_crowns > red_crowns else Side.RED
                return
            if self.time >= self.OVERTIME_LIMIT:
                # Tiebreaker: highest remaining lowest-HP tower or total tower HP
                blue_hp = self.total_tower_hp(Side.BLUE)
                red_hp = self.total_tower_hp(Side.RED)
                self.done = True
                if abs(blue_hp - red_hp) < 1e-6:
                    self.winner = None
                else:
                    self.winner = Side.BLUE if blue_hp > red_hp else Side.RED

    def total_tower_hp(self, side: Side) -> float:
        return sum(t.hp for t in self.towers[side])

    def result(self) -> MatchResult:
        return MatchResult(
            winner=self.winner,
            blue_crowns=self.players[Side.BLUE].crowns,
            red_crowns=self.players[Side.RED].crowns,
            elapsed_time=round(self.time, 2),
            blue_tower_hp=round(self.total_tower_hp(Side.BLUE), 1),
            red_tower_hp=round(self.total_tower_hp(Side.RED), 1),
        )

    def observe(self, side: Side) -> list[float]:
        """Return a normalized 22-dimensional state vector from `side`'s perspective."""
        me = self.players[side]
        opp = self.players[side.opponent]
        my_towers = self.towers[side]
        opp_towers = self.towers[side.opponent]

        lane_friendly_hp = [0.0, 0.0]
        lane_enemy_hp = [0.0, 0.0]
        lane_threat = [0.0, 0.0]

        for u in self.units:
            if not u.alive:
                continue
            if u.side == side:
                lane_friendly_hp[u.lane] += u.hp / 3000.0
            else:
                lane_enemy_hp[u.lane] += u.hp / 3000.0
                # Threat increases as enemy approaches our side
                proximity = (
                    max(0.0, (self.ARENA_HEIGHT - u.y) / self.ARENA_HEIGHT)
                    if side == Side.BLUE
                    else max(0.0, u.y / self.ARENA_HEIGHT)
                )
                lane_threat[u.lane] += (u.hp / 3000.0) * proximity

        hand_costs = [CARD_REGISTRY[c].elixir / 10.0 for c in me.hand]
        hand_playable = [1.0 if me.elixir >= CARD_REGISTRY[c].elixir else 0.0 for c in me.hand]

        return [
            me.elixir / self.MAX_ELIXIR,
            opp.elixir / self.MAX_ELIXIR,
            min(1.0, self.time / self.OVERTIME_LIMIT),
            1.0 if self.time >= self.DOUBLE_ELIXIR_TIME else 0.0,
            my_towers[0].hp / my_towers[0].max_hp,
            my_towers[1].hp / my_towers[1].max_hp,
            my_towers[2].hp / my_towers[2].max_hp,
            opp_towers[0].hp / opp_towers[0].max_hp,
            opp_towers[1].hp / opp_towers[1].max_hp,
            opp_towers[2].hp / opp_towers[2].max_hp,
            min(2.0, lane_friendly_hp[0]),
            min(2.0, lane_friendly_hp[1]),
            min(2.0, lane_enemy_hp[0]),
            min(2.0, lane_enemy_hp[1]),
            min(2.0, lane_threat[0]),
            min(2.0, lane_threat[1]),
            *hand_costs,
            *hand_playable[:2],
        ]

    def render_ascii(self) -> str:
        """Render a compact ASCII summary of the current arena state."""
        bt = self.towers[Side.BLUE]
        rt = self.towers[Side.RED]
        bp = self.players[Side.BLUE]
        rp = self.players[Side.RED]
        blue_units = sum(1 for u in self.units if u.side == Side.BLUE)
        red_units = sum(1 for u in self.units if u.side == Side.RED)
        return (
            f"t={self.time:5.1f}s | "
            f"BLUE(crowns={bp.crowns}, elixir={bp.elixir:4.1f}, units={blue_units:2d}, "
            f"L={bt[0].hp:4.0f} R={bt[1].hp:4.0f} K={bt[2].hp:4.0f}) vs "
            f"RED(crowns={rp.crowns}, elixir={rp.elixir:4.1f}, units={red_units:2d}, "
            f"L={rt[0].hp:4.0f} R={rt[1].hp:4.0f} K={rt[2].hp:4.0f})"
        )
