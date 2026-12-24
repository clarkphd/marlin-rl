# Communications between vehicles

Platforms never read each other's state. What one knows of another arrives as a message through
the modelled ocean, and this page says how to see those messages, what decides whether one
arrives, and what is not modelled.

## See every message

```bash
marlin comms examples/scenarios/four_auv_phorcys_relay.json --policy greedy --episodes 16 --out messages.csv --plot messages.png
```

It prints who reached whom and why the other messages failed. `messages.csv` has one row for
each message and each vehicle that listens:

| Column | Meaning |
|---|---|
| `sent_h`, `sender`, `receiver` | When, from whom, to whom |
| `distance_km`, `sender_depth_m`, `receiver_depth_m` | Where the two were |
| `snr_db`, `chance` | Signal-to-noise ratio in the modem's band after fading, and the chance of reading the packet at that ratio |
| `fate` | `arrived`, `too many bit errors`, `overlapped another message`, `receiver was sending` or `receiver lacks the key` |
| `heard_source`, `level_db` | The content: did the sender's sonar detect the source, and at what level |
| `passed_on` | Other vehicles' reports in the message, as `origin:number of vehicles that passed it on` |
| `news` | Which of those reports the receiver did not know yet |
| `error_before_m`, `error_after_m` | The receiver's localisation error before and after that step |

![Who hears whom, arrivals against distance, and how news reached a reader](images/messages.png)

`marlin animate` shows the same messages as lines on the map.

## What decides whether a message arrives

1. **Loss** from the sender to the receiver: spreading and absorption, or, with
   `"model": {"type": "band_field"}`, the wave solution averaged over the modem's band, which has
   shadow zones and convergence zones.
2. **Noise** in the modem's band, from the scenario's noise model.
3. **Fading**: with `"fading": "rayleigh"` each packet at each receiver draws its own level.
4. **Bit errors**: the chance of a wrong symbol for orthogonal signals received without a phase
   reference, then the error correction, if the modem has any. One error too many loses the packet.
5. **Time**: a packet arrives after the travel time of sound and occupies its receiver for its
   duration. Two that overlap at a receiver are both lost, and nobody receives while sending.
6. **Key**: a receiver with another `key` hears the packet and cannot read it.

## Settings of a modem

| Setting | Meaning |
|---|---|
| `transmits`, `receives` | `false` makes a vehicle that only listens, or one that only talks |
| `key` | Who can read whom |
| `security_bits` | Bits that encryption and authentication add to a packet (224 for a 96-bit nonce and a 128-bit tag; none for Phorcys, whose keys are placed before the mission) |
| `alphabet` | Number of orthogonal signals: 2 for frequency-shift keying, 64 for Phorcys |
| `codeword_symbols`, `code_symbol_bits`, `code_data_bits`, `code_corrects` | The error correction |
| `frame_bits` | Payload sizes that the format has |
| `relays` (of the platform) | Each message also carries the newest report the vehicle holds of every other one |

`four_auv_one_way_modems.json` has one vehicle that only transmits and one that only receives.

## Phorcys

`marlin.comms.phorcys("medusa")` makes a modem with the timing of the open Phorcys V0
long-payload format, in the bands `stheno` (20 to 28 kHz), `euryale` (8 to 12 kHz) and `medusa`
(800 to 1,500 Hz).

* **Published, and reproduced by a test:** the bands, the frame sizes, 64 orthogonal signals of 64
  or 128 chips, and the durations of 16 frame types in the
  [Popoto modem manual](https://docs.popotomodem.com/user-manual/pmm4511/api-reference/phorcys/phorcys-lp-waveform-summary).
  The duration of a 32-byte frame in the lowest band agrees with
  [J. Neasham's 2022 talk](http://bts.fer.hr/btsweb/wp-content/uploads/2022/11/BTS-2022-Jeff-Neasham.pdf).
* **Worked out from those durations:** codewords of 63 six-bit symbols for each 32 bytes.
* **Assumed:** that 7 wrong symbols in a codeword can be corrected. The specification would settle it.
* **Not modelled:** the cipher itself, how the signal is hidden in noise, how keys change, and the
  coherent receiver, which needs a weaker signal than the detector here.

## What is not modelled

* Doppler shift, and echoes that smear one symbol into the next. Fading is one level for a whole packet.
* Fading that lasts from one packet to the next, or that two receivers share.
* Interference from other modems, ships or sonars; and an adversary that jams, replays or listens.
* Acknowledgements and repeats. A lost report is not sent again.
* Relays in the batched environment work for sources at rest and without ranging between vehicles.
