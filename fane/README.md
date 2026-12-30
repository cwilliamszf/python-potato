# The Fane of the Four Thrones

A text adventure with d20 rules, written in [Blood](https://github.com/anomalyco/blood).

The Cult of the Sundered Crown was broken twelve winters ago. Now smoke rises again from its
fane in the hills above the Blackmire. Starting in the village of Thornwick, you clear the
brigands from the old toll-keep and find the letter that shows the way through the marsh. In
the fane, you take a sigil-stone from each of the four elemental chapels. The four stones open
the seal over the undercroft, where Sereth, Voice of the Four Thrones, is waiting.

## Running it

```sh
export PATH="$HOME/.blood/bin:$PATH"
cd fane
blood run                  # dice seeded from the clock
blood run -- --seed 42     # replay a particular game
blood build -o fane-game   # a native binary
```

## Rules

- **Characters.** Pick a fighter, cleric, rogue or wizard. Ability scores are rolled as 4d6,
  dropping the lowest die, and the highest scores go where the class needs them. Ability
  modifiers follow the usual table: (score / 2) − 5.
- **Combat.** Initiative is d20 + DEX against the foes' d20 + 1. An attack hits when
  d20 + attack bonus meets or beats the target's AC. A natural 1 always misses. A natural 20
  always hits and doubles the damage dice. Foes act after each of your actions.
- **Class powers.** Each power has a limited number of uses, restored by rest.
  - Fighter, *surge*: two attacks in one turn.
  - Cleric, *heal*: restores hit points.
  - Rogue, *feint*: a sneak attack on demand. A rogue who wins initiative also gets a free
    sneak attack on the first hit.
  - Wizard, *missile*: bolts of force that never miss.
- **Saving throws.** Two chapels are trapped. A Reflex save against the trap's DC halves the
  damage. Sereth's elemental lash, cast every third round, allows the same save.
- **Advancement.** Levels 2 to 5 come at 50, 180, 400 and 750 XP. Each level adds hit points
  and attack bonus and restores your class power.
- **Rest and supplies.** Resting in Thornwick restores everything. Resting in the wilds
  restores half your hit points, and a cult patrol finds you 1 time in 6. The chapel in
  Thornwick sells healing potions for 25 gold.

Type `help` in the game for the full command list.

## Tests

```sh
blood test
```

The tests cover character creation, the locked marsh track and nave seal, loot, the potion
shop, resting, leveling, death, victory and seeded replays. One test plays the whole route
on 40 seeds for each class. With the current numbers, that automated player wins about 29
of 40 games as a fighter and 13 to 15 as a cleric, rogue or wizard. It never walks back to
Thornwick to rest or buy potions, so a human player should do better.
