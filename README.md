# Dual Mono Amp Design

A dual-mono DAC and vacuum tube headphone amplifier, designed from the ground up to drive high-impedance (600 Ω) headphones directly from tubes, with no output transformer.

Each channel has its own AK4493 DAC, ultra-low-noise power regulation and tube output stage, so the left and right signal paths stay fully independent from the digital input to the headphone jack.

![The amplifier running, tubes glowing](images/amp_glow.jpg)

## Highlights

- **Transformerless tube output stage.** A 6922 triode gain stage feeds a 6H30 White cathode follower, which lowers the output impedance enough to drive 600 Ω headphones directly.
- **Model-driven operating point.** The tube operating points were optimized with my [Tube Performance Calculator](https://github.com/tiedyefreak22/Tube-Performance-Calculator), which predicts gain and harmonic distortion straight from datasheet plate curves. The cathode follower's 402 Ω anode and 249 Ω cathode resistors come directly from the calculator's optimized 6H30 operating point.
- **SPICE-verified.** The gain and output stages were simulated in LTspice with triode models across several tube pairings before layout.
- **Dual-mono digital front end.** Two AK4493 DACs, one per channel, each with its own LT3042 ultra-low-noise LDO regulators.
- **Custom volume control.** A Teensy 4 reads an RGB rotary encoder for volume, with color feedback.
- **Fully custom PCBs.** Schematics and boards were designed in EAGLE, and every revision has been fabricated from the Gerbers in this repo.

## Tube output stage

The output stage of each channel:

1. A 6922 (Electro-Harmonix 6922EH) **gain stage** with a constant-current-source plate load (LM317-based), which keeps gain high and distortion low.
2. A DC-coupled 6H30 (Sovtek 6H30Pi-EB) **White cathode follower**, which provides the low output impedance needed to drive headphones without a transformer.
3. A film-capacitor output coupling network with zener protection.

![Electro-Harmonix 6922EH gain tube next to a Sovtek 6H30Pi-EB output tube](images/tubes_closeup.jpg)

*The current tube complement: an Electro-Harmonix 6922EH gain tube (left) and a Sovtek 6H30Pi-EB cathode follower (right).*

![Tube output stage schematic](images/tube_stage_schematic.png)

*Tube gain and output stage schematic, both channels (`DAC_GainOutputStage8.sch`). Rendered from the EAGLE file.*

![Tube output stage PCB layout](images/tube_stage_board.png)

*Tube gain and output stage PCB, with top copper in gold and bottom copper in blue (`DAC_GainOutputStage8.brd`). Rendered from the EAGLE file.*

## DAC and power stage

![Dual AK4493 DAC schematic](Schem.png)

*Dual AK4493 DAC stage with LT3042 regulators.*

## Prototype 1

![Prototype 1 assembled on its test base, with the tube boards, power supply, toroidal transformers and display](images/amp_full_build.jpg)

*Prototype 1 on its test base: the tube output boards and Wima output capacitors (left), the high-voltage power supply (center), and the enclosed toroidal power transformers (right), with the display above.*

![Top view of Prototype 1 showing the tube output stage boards and the power supply board](images/amp_top_view.jpg)

*Top view: tube output stages on the left and the high-voltage supply with its 450 V filter capacitors in the center.*

## Build history

![An earlier prototype of the tube output stage, with Wima film output capacitors and a separate power supply board](images/prototype_earlier.jpg)

*An earlier prototype of the output stage, which used 5687 gain tubes. The large red capacitors are the Wima 30 µF/400 V film output coupling caps.*

## Status

- [x] **Prototype 1** built: separate DAC, power supply and tube output stage boards. It sounds beautiful, though its performance hasn't been measured objectively yet.
- [ ] **Prototype 2** in design: combines the power electronics, DAC stage and tube output stage on a single board (`AK4493-Combi10`).
- [ ] Bench measurements (THD+N, frequency response, output impedance, noise floor), compared against the Tube Performance Calculator's predictions

## Repository layout

| Path | Contents |
| --- | --- |
| `DAC_GainOutputStage8.*` | Tube gain and output stage, current revision |
| `DualMonoPSU4.*` | Dual-mono power supply |
| `AK4493-v1.64_26.*`, `AK4493_Breakout_2.*` | DAC boards |
| `LT3042_Breakout.*`, `LDO Design Block.brd` | Low-noise regulator boards |
| `SN74ABT273DBR_Breakout.*` | Digital interface breakout |
| `AK4493-Combi10.*` | Prototype 2: combined single-board design |
| `RGB_Rotary_Encoder_Volume_Control/` | Teensy 4 firmware for the volume control |
| `SPICE/` | LTspice simulations and triode models |
| `Gerbers/` | Fabrication files for each board revision |
| `Master BOM.xlsx` | Bill of materials |
| `DAC_OutputStage 4 v14.f3z` | Fusion 360 design file |
| `Archive/`, `Reference/` | Earlier revisions and reference material |

## Related projects

- [Tube Performance Calculator](https://github.com/tiedyefreak22/Tube-Performance-Calculator): predicts tube stage gain and distortion from plate curves, used to set this amplifier's operating points.
- [Mouser-API](https://github.com/tiedyefreak22/Mouser-API): scripts that automate parts ordering through Mouser's API.

## Acknowledgments

Triode SPICE models in `SPICE/` are by Ayumi Nakabayashi.
