# White City indoor office

Data prepared for the shared CANOPY Viewer. Scenario registration is in preparation. This indoor concept scene and the Imperial Corridor city scene have separate coordinate frames and data inventories.

## How this scenario was produced

Yueyan Li produced the concept office layout. All 21 doors are assumed open. Boyang Chen supplied six simulated ventilation snapshots. The eight-aircraft mission was replanned on the final snapshot. The acoustic observations and reconstruction used an earlier prescribed temperature and wind field. They describe a different simulation from the six ventilation snapshots, so the reconstructed values cannot be compared directly with those snapshots. The animated people are illustrative. The sixteen items below describe imported historical results; none claims a registered CANOPY Method version.

The retained private input fingerprint for the five earlier snapshots is `78b998a6fb509974c261f5416698a4fd5cf3473cd79f3290507289e9510ff768`. The final VTI payload fingerprint is `7bf2fe7dc2878860ccf8b1e3e0659eda063e11d97cc1f96659b356ae5c45b740`. The source presentation is pinned in the snapshot manifest. See the [WavePde implementation](https://github.com/RAMU-5/WavePde-UAV-Path-Model/tree/e51f072b35038c151fbeaaf97a94895682d99eba/model) and the [CANOPY method guide](https://github.com/CANOPY-WORLD/canopy/blob/6d0cbfc0b7e5a00495a8ef0c1c317c90213976ad/model/docs/framework/method-guide.md).

## Reading the snapshot

Office coordinates are local east, north and up in metres. The glTF scene uses Y-up. The processed per-plane payloads are zlib streams without executable wrappers. The decompressed buffer contains six little-endian uint16 arrays in grid.json fieldOrder, then two little-endian float32 arrays of in-plane velocity. Horizontal planes have 512 × 512 cells; vertical planes have 33 rows of 512 cells. Each time entry supplies its own encoding bounds. The final time uses files directly under ventilation/, earlier times use t<step>/. Stored plane indices identify the retained cuts; consumers should show their actual coordinates. All routes, exchanges, observations and inverse estimates are simulated.

Public availability does not grant a new blanket license: retain each source's notices and usage restrictions. Three.js and meshoptimizer use MIT licences. The derived results are the CANOPY group's work. Source notices accompany the snapshot.

## Ventilation — field preparation and display

1. **Coordinates.** Local physical axes are east, north and up. Grid coordinates in centimetres are multiplied by 0.01. The corner origin in metres is **(−2.97, −1.65, −1.32)**. For a zero-based index (i,j,k), the cell centre is `origin + 0.11 × (i+½, j+½, k+½)` m. VTI cells are read in array order `[k,j,i]`, shape `(48,512,512)`. At 20 min the 33 displayed heights are k = 13…45, or 0.165…3.685 m relative to the model datum. The model floor top is about +0.11 m. The five earlier exports store 20 horizontal, 62 east–west and 59 north–south cuts apiece.

2. **Time.** Simulation seconds = step × 0.03. The six snapshots represent **5, 7.5, 10, 12.5, 15 and 20 min**. In the last one, the VTI also reports `time_reference_units=400` and `people_trajectory_time_s=2`. These are separate quantities. Selecting a time displays the field at that saved instant.

3. **Indoor air.** A display cell passes if `fluid_mask == 1`, `person_id == 0` and its horizontal centre lies inside the office footprint. The polygon test toggles a Boolean for each ray/edge crossing using half-open edge inequalities. This is the even–odd rule. The code does not accumulate a signed winding number. Rejected cells are transparent.

4. **Speed and direction.** For **q** = (u,v,w) in m/s, speed = √(u²+v²+w²) on every plane. Arrows and streamlines instead use (u,v) horizontally, (u,w) on an east–west section, and (v,w) on a north–south section. A moving mark indicates streamline direction within that snapshot. It does not track a parcel across the six times. Temperature is °C, relative humidity is %, and CO₂ is ppm.

5. **Velocity gradient.** With (h=0.11) m, e.g. ∂u/∂x ≈ [u(i+1,j,k) − u(i−1,j,k)]/(2h), in s⁻¹. The rows of G are velocity components and the columns are east, north and up derivatives. The derivative mask requires the centre and its six face neighbours to pass item 3. Values outside that stencil are excluded from derivative statistics, encoding and display.

6. **Q and vorticity.** S = (G+Gᵀ)/2, Ω = (G−Gᵀ)/2, Q = (‖Ω‖²_F−‖S‖²_F)/2 = −tr(G²)/2, in s⁻². Vorticity magnitude = ‖(∂w/∂y−∂v/∂z, ∂u/∂z−∂w/∂x, ∂v/∂x−∂u/∂y)‖₂, in s⁻¹. We derived both from Boyang’s velocities. They are scalar slices.

7. **Scalar encoding.** For each exported variable and time, code = round[(value−lo)·65534/(hi−lo)] on valid cells. Decode with value = lo + code·(hi−lo)/65534. Unsigned little-endian 16-bit code 65535 denotes missing data. The exporter checks reconstruction error ≤ 0.501 quantisation steps. The two projected velocity components remain little-endian float32; the mask controls validity. Encoding bounds and shared display limits serve different purposes. Values outside the selected colour range use its endpoint colours.

## Acoustic survey — forward calculation and inverse estimate

8. **Sound speed.** c(T) = 331.3√(1+T/273.15) m/s for temperature T in °C. The forward solver sets c²_xy = c²_z = c(T)². The paired reference uses T₀ = 20 °C and zero wind on the same grid, with the same moving receiver.

9. **Wave propagation.** The upstream JAX kernel is `model/solve_all.py:step_kernel` in RAMU-5/WavePde-UAV-Path-Model at `e51f072b35038c151fbeaaf97a94895682d99eba`. The retained upstream file and local runtime file both have SHA-256 `a3b184d5fa278cd424a5bfc9209359cc0749e3f42c05d2df3a6c3cf946a0efbd`. For A = q·∇, a = (q·∇)q in m/s² and ψ the simulated pressure-like signal, the implemented right-hand side is

   `R = ∇·(c²∇ψ) + s − 2A[(ψⁿ−ψⁿ⁻¹)/Δt] − A(Aψⁿ) − a·∇ψⁿ`.

   The nested advection and explicit acceleration are both present in code. The undamped step is `ψⁿ⁺¹ = 2ψⁿ − ψⁿ⁻¹ + Δt²R`. The source is a spatial Gaussian of width one grid cell, normalised over air, multiplied by exp[−½((t−1.8 ms)/0.40 ms)²]. The implementation then multiplies by the sponge and free-cell mask and zeros the outer faces. The outer sponge uses six cells; solid centres are fixed at zero. This boundary prescription does not model measured wall reflectivity. The driver enforces Δt ≤ h/[√3(c_max+|q|_max)] and chooses Δt = 0.55h/(√3·350 m/s). The retained main-corridor trace used h = 0.10 m and Δt ≈ 90.73 µs.

10. **First arrival.** For y = |ψ| at the moving receiver, take the first local maximum strictly above 5% of the trace maximum. For adjacent samples a,b,c about that peak, δ = (a−c)/[2(a−2b+c)]. Require negative curvature and |δ| ≤ ½ sample (within numerical tolerance). With zero-based index i, the reported flight time is (i+1+δ)Δt−1.8 ms. Receivers are trilinearly interpolated; the emitter is held at the transmit position for each pulse. Subtract the matched still-air reference time. A pair is admitted only if both traces resolve, peak indices differ by at most two samples and their amplitude ratio lies in [0.5,2]. A reciprocal observation needs both directions.

11. **Straight-ray travel-time model.** About c₀ = c(20 °C), the first-order residual for one directed observation is

   `δt ≈ −Σᵢ ℓᵢ [δTᵢ / (2(273.15+20)c₀) + (uᵢ nₓ + vᵢ nᵧ)/c₀²]`.

   Here ℓᵢ is the 3D path length in the cell in metres, n is the 3D source-to-receiver unit direction, and δt is in seconds. The two recovered wind components are horizontal. The source and receiver positions must lie within 0.12 m of the slice. The 2 m horizontal inversion cells must be at least half air. This linearised straight-ray model consumes the synthetic wave measurements of items 8–10.

12. **Reciprocity.** Form the half-sum (δt_AB+δt_BA)/2 and half-difference (δt_AB−δt_BA)/2 of the reference-subtracted times. With exactly reversed paths the former isolates the temperature term and the latter isolates along-path wind. For moving microphones the two paths can differ. The production fit forms half-sum and half-difference rows from the two actual directed paths and jointly estimates temperature and wind.

13. **Inverse fit and uncertainty.** The estimate minimises ‖(Gm−d)/σ_pair‖² + ‖Λ_s Dm‖² + ‖Λ_r m‖². Here m stacks (δT,u,v), D takes differences between adjacent air cells, d is the paired data and G is the travel-time sensitivity matrix. Independent one-way timing jitter σ = 10 µs gives σ_pair = σ/√2. Smoothing multipliers are (0.8,1.2,1.2); reference-state multipliers are (0.18,0.16,0.16), applied before squaring. These are numerical weights for the stated units. LSQR uses absolute and relative tolerances 10⁻⁹ and a 2400-iteration cap. The sensitivity run uses 30 trials at each of 0, 1, 2 and 5 cm radial RMS position error.

14. **Where a reconstruction can be shown.** The whole-floor replay requires **three distinct links**, at least **1 m** of total ray length within the cell, and at least one pair of bearings **30° apart** using arccos(|n₁·n₂|). Reciprocal directions and repeated transmissions on the same line count once. Cells failing the rule are left blank for interpretation. The retained reconstruction reports give 10 qualified cells at 2.6 m and 2 at 2.1 m. An earlier diagnostic calculated λ_min(Σ nnᵀ), with λ_min = [Mₓₓ+Mᵧᵧ−√((Mₓₓ−Mᵧᵧ)²+4Mₓᵧ²)]/2. The older diagnostic used a >0.15 subset for an additional metric; the whole-floor display mask uses the three tests above.

## Flight and schedule

15. **Wind-aware routes.** The same WavePde library supplies an arrival-time field for a planning wave travelling at an assumed aircraft airspeed of **0.8 m/s**. It uses the local velocity field and acceleration from item 9, with the urban altitude penalty disabled (`reg_low_factor=1`). For an ordinary 3D leg the planner descends −∇T from destination toward source, returning waypoints in flight order. T here is arrival time in seconds. The indoor driver sets Δt = min(0.04 s, 0.9h/[√3(0.8+|q|_max)]). Vertical docking and narrow door passages have separate handling. Directed legs are checked against the donor-supported grid along segments at ≤1 cm sample spacing. Only the final snapshot drives these routes. The design-geometry clearance and donor-grid clearance are distinct: the retained comparison reports ≥0.50163 m on the former, and 0.30–0.49 m at three donor-grid doorways.

16. **Scheduling and battery exchange.** The clock has 240 ticks of 5 s (20 min). Let B be charge in assumed pack units. On an occupied movement tick, B_next = B−4; a stationary tick consumes 0 in this model. A completed two-tick exchange restores B to 75. Eight aircraft share four modules with two parking berths each and one simultaneous swap per module. The coverage-prioritised scheduler seeds visits with a greedy dispatch and selects feasible start ticks subject to the measurement window, aircraft separation and module reservations. In the final snapshot replay it served 36 of 46 requested rounds and scheduled 76 exchanges. FieldFleet has a separately retained comparison replay. The plotted mission uses the local coverage-prioritised scheduler. The earlier acoustic mission completed 38 rounds with 80 swaps.


The validator requires Python 3.11 or later. The source notices reproduce the wording used by the original presentation.
