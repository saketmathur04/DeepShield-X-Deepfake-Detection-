/**
 * DeepShield-X Cyber Forensic Audio Synthesizer
 * Built with Web Audio API for zero-dependency, ultra-low-latency futuristic sound FX.
 */

class CyberAudioEngine {
  private ctx: AudioContext | null = null;
  private isMuted: boolean = false;
  private volume: number = 1.0; // 0.0 to 1.5
  private masterGain: GainNode | null = null;
  private compressor: DynamicsCompressorNode | null = null;
  private activeScanOsc: OscillatorNode | null = null;
  private activeScanSub: OscillatorNode | null = null;
  private activeScanGain: GainNode | null = null;
  private listeners: Set<(muted: boolean) => void> = new Set();
  private volumeListeners: Set<(volume: number) => void> = new Set();

  constructor() {
    if (typeof window !== "undefined") {
      const saved = localStorage.getItem("deepshield_audio_muted");
      this.isMuted = saved === "true";
      const savedVol = localStorage.getItem("deepshield_audio_volume");
      if (savedVol) {
        const parsed = parseFloat(savedVol);
        if (!isNaN(parsed) && parsed >= 0 && parsed <= 1.5) {
          this.volume = parsed;
        }
      }
    }
  }

  private getContext(): AudioContext | null {
    if (typeof window === "undefined") return null;
    if (!this.ctx) {
      const AudioContextClass = window.AudioContext || (window as any).webkitAudioContext;
      if (AudioContextClass) {
        this.ctx = new AudioContextClass();
      }
    }
    if (this.ctx && this.ctx.state === "suspended") {
      this.ctx.resume().catch(() => {});
    }
    if (this.ctx && !this.masterGain) {
      try {
        // High-fidelity Dynamics Compressor ensures boosted sound is punchy and loud without clipping
        this.compressor = this.ctx.createDynamicsCompressor();
        this.compressor.threshold.setValueAtTime(-10, this.ctx.currentTime);
        this.compressor.knee.setValueAtTime(24, this.ctx.currentTime);
        this.compressor.ratio.setValueAtTime(8, this.ctx.currentTime);
        this.compressor.attack.setValueAtTime(0.003, this.ctx.currentTime);
        this.compressor.release.setValueAtTime(0.18, this.ctx.currentTime);

        this.masterGain = this.ctx.createGain();
        this.masterGain.gain.setValueAtTime(this.isMuted ? 0 : this.volume * 1.35, this.ctx.currentTime);

        this.masterGain.connect(this.compressor);
        this.compressor.connect(this.ctx.destination);
      } catch {
        // Fallback if compressor unsupported
      }
    }
    return this.ctx;
  }

  public getDestination(): AudioNode {
    const ctx = this.getContext();
    if (this.masterGain) {
      return this.masterGain;
    }
    return ctx ? ctx.destination : ({} as AudioNode);
  }

  public toggleMute(): boolean {
    this.isMuted = !this.isMuted;
    if (typeof window !== "undefined") {
      localStorage.setItem("deepshield_audio_muted", String(this.isMuted));
    }
    if (this.masterGain && this.ctx) {
      this.masterGain.gain.setValueAtTime(this.isMuted ? 0 : this.volume * 1.35, this.ctx.currentTime);
    }
    this.listeners.forEach((cb) => cb(this.isMuted));
    if (!this.isMuted) {
      this.playCyberClick();
    }
    return this.isMuted;
  }

  public getMuted(): boolean {
    return this.isMuted;
  }

  public setVolume(vol: number): number {
    this.volume = Math.max(0.1, Math.min(1.5, vol));
    if (typeof window !== "undefined") {
      localStorage.setItem("deepshield_audio_volume", String(this.volume));
    }
    if (this.masterGain && this.ctx) {
      this.masterGain.gain.setValueAtTime(this.isMuted ? 0 : this.volume * 1.35, this.ctx.currentTime);
    }
    this.volumeListeners.forEach((cb) => cb(this.volume));
    this.playCyberClick(2100);
    return this.volume;
  }

  public getVolume(): number {
    return this.volume;
  }

  public subscribe(cb: (muted: boolean) => void): () => void {
    this.listeners.add(cb);
    return () => this.listeners.delete(cb);
  }

  public subscribeVolume(cb: (vol: number) => void): () => void {
    this.volumeListeners.add(cb);
    return () => this.volumeListeners.delete(cb);
  }

  /**
   * Subtle futuristic UI click / tick on hover or button press
   */
  public playCyberClick(pitch: number = 1800) {
    if (this.isMuted) return;
    const ctx = this.getContext();
    if (!ctx) return;

    try {
      const dest = this.getDestination();
      const now = ctx.currentTime;
      const osc = ctx.createOscillator();
      const gain = ctx.createGain();

      osc.type = "sine";
      osc.frequency.setValueAtTime(pitch, now);
      osc.frequency.exponentialRampToValueAtTime(400, now + 0.04);

      gain.gain.setValueAtTime(0.24, now);
      gain.gain.exponentialRampToValueAtTime(0.001, now + 0.04);

      osc.connect(gain);
      gain.connect(dest);

      osc.start(now);
      osc.stop(now + 0.045);
    } catch {
      // Audio autoplay policy fallback
    }
  }

  /**
   * Ascending scan activation chirp with resonant cyber frequency sweep (LOUD & CRISP)
   */
  public playScanStart() {
    if (this.isMuted) return;
    const ctx = this.getContext();
    if (!ctx) return;

    try {
      const dest = this.getDestination();
      const now = ctx.currentTime;

      // Primary carrier sweep
      const osc1 = ctx.createOscillator();
      const gain1 = ctx.createGain();
      osc1.type = "sawtooth";
      osc1.frequency.setValueAtTime(260, now);
      osc1.frequency.exponentialRampToValueAtTime(1800, now + 0.32);

      // Lowpass resonant filter for futuristic cyberpunk tone
      const filter = ctx.createBiquadFilter();
      filter.type = "lowpass";
      filter.frequency.setValueAtTime(900, now);
      filter.frequency.exponentialRampToValueAtTime(3600, now + 0.32);
      filter.Q.value = 6;

      gain1.gain.setValueAtTime(0.05, now);
      gain1.gain.linearRampToValueAtTime(0.48, now + 0.06);
      gain1.gain.exponentialRampToValueAtTime(0.001, now + 0.35);

      osc1.connect(filter);
      filter.connect(gain1);
      gain1.connect(dest);

      osc1.start(now);
      osc1.stop(now + 0.36);

      // Sub-bass thump for tactical authority
      const sub = ctx.createOscillator();
      const subGain = ctx.createGain();
      sub.type = "sine";
      sub.frequency.setValueAtTime(150, now);
      sub.frequency.exponentialRampToValueAtTime(45, now + 0.22);

      subGain.gain.setValueAtTime(0.65, now);
      subGain.gain.exponentialRampToValueAtTime(0.001, now + 0.24);

      sub.connect(subGain);
      subGain.connect(dest);

      sub.start(now);
      sub.stop(now + 0.25);

      // Trigger computer telemetry burst
      this.playComputerDataChatter(now + 0.08);
    } catch {
      // Audio autoplay policy fallback
    }
  }

  /**
   * Iconic Cosmic Computer Communication Motif (Koi Mil Gaya / Sci-Fi Extraterrestrial Transmission)
   * Pristine, professional, harmonic 5-tone celestial chime progression with dual-detuned chorus,
   * resonant shimmer, and analog warmth. Professional cinematic tone, not goofy or cartoonish.
   */
  public playCosmicTransmission() {
    if (this.isMuted) return;
    const ctx = this.getContext();
    if (!ctx) return;

    try {
      const dest = this.getDestination();
      const now = ctx.currentTime;
      // Celestial 5-tone frequency progression (F4, G4, Eb4, Bb3, C5)
      // Professional harmonic intervals evoking deep-space cosmic contact
      const notes = [
        { freq: 349.23, dur: 0.32, vol: 0.48 }, // F4
        { freq: 392.00, dur: 0.32, vol: 0.50 }, // G4
        { freq: 311.13, dur: 0.34, vol: 0.52 }, // Eb4
        { freq: 233.08, dur: 0.38, vol: 0.58 }, // Bb3 (deep grounding tone)
        { freq: 523.25, dur: 0.75, vol: 0.62 }, // C5 (resonant resolving chime)
      ];

      let noteTime = now;
      notes.forEach((n, idx) => {
        const toneStart = noteTime;
        const dur = n.dur;

        // Primary celestial tone (pure sine)
        const osc1 = ctx.createOscillator();
        const gain1 = ctx.createGain();
        osc1.type = "sine";
        osc1.frequency.setValueAtTime(n.freq, toneStart);

        // Warm detuned unison oscillator (+1.8 Hz) for analog synthesizer width
        const osc2 = ctx.createOscillator();
        const gain2 = ctx.createGain();
        osc2.type = "triangle";
        osc2.frequency.setValueAtTime(n.freq + 1.8, toneStart);

        // Subtle bell harmonic overtone (2nd harmonic / octave)
        const overtone = ctx.createOscillator();
        const overGain = ctx.createGain();
        overtone.type = "sine";
        overtone.frequency.setValueAtTime(n.freq * 2.0, toneStart);

        // Resonant lowpass filter to produce warm, lush, cinematic bell envelope
        const filter = ctx.createBiquadFilter();
        filter.type = "lowpass";
        filter.frequency.setValueAtTime(n.freq * 3.4, toneStart);
        filter.Q.value = 3.2;

        // Envelopes
        gain1.gain.setValueAtTime(0.001, toneStart);
        gain1.gain.linearRampToValueAtTime(n.vol, toneStart + 0.025);
        gain1.gain.exponentialRampToValueAtTime(0.0001, toneStart + dur);

        gain2.gain.setValueAtTime(0.001, toneStart);
        gain2.gain.linearRampToValueAtTime(n.vol * 0.55, toneStart + 0.03);
        gain2.gain.exponentialRampToValueAtTime(0.0001, toneStart + dur * 0.85);

        overGain.gain.setValueAtTime(0.001, toneStart);
        overGain.gain.linearRampToValueAtTime(n.vol * 0.35, toneStart + 0.015);
        overGain.gain.exponentialRampToValueAtTime(0.0001, toneStart + dur * 0.6);

        // Connections
        osc1.connect(gain1);
        osc2.connect(gain2);
        overtone.connect(overGain);

        gain1.connect(filter);
        gain2.connect(filter);
        overGain.connect(filter);

        filter.connect(dest);

        osc1.start(toneStart);
        osc1.stop(toneStart + dur + 0.05);

        osc2.start(toneStart);
        osc2.stop(toneStart + dur + 0.05);

        overtone.start(toneStart);
        overtone.stop(toneStart + dur + 0.05);

        noteTime += (idx === 3 ? 0.35 : 0.26);
      });
    } catch {
      // Autoplay fallback
    }
  }

  /**
   * Supercomputer High-Tech Data Telemetry Chatter
   * Microsecond multi-frequency chirps simulating quantum cryptographic computation & model execution
   */
  public playComputerDataChatter(startTime?: number) {
    if (this.isMuted) return;
    const ctx = this.getContext();
    if (!ctx) return;

    try {
      const dest = this.getDestination();
      const start = startTime ?? ctx.currentTime;
      const microPitches = [1760, 2349, 1975, 2793, 2093];

      microPitches.forEach((p, idx) => {
        const t = start + idx * 0.035;
        const osc = ctx.createOscillator();
        const gain = ctx.createGain();

        osc.type = "sine";
        osc.frequency.setValueAtTime(p, t);
        osc.frequency.exponentialRampToValueAtTime(p * 0.85, t + 0.025);

        gain.gain.setValueAtTime(0.001, t);
        gain.gain.linearRampToValueAtTime(0.20, t + 0.005);
        gain.gain.exponentialRampToValueAtTime(0.0001, t + 0.028);

        osc.connect(gain);
        gain.connect(dest);

        osc.start(t);
        osc.stop(t + 0.03);
      });
    } catch {
      // Autoplay fallback
    }
  }

  /**
   * Media File Ingest & Biometric Target Acquisition Sound
   * Plays when user uploads an image/video, locking onto forensic frames
   */
  public playMediaIngest() {
    if (this.isMuted) return;
    const ctx = this.getContext();
    if (!ctx) return;

    try {
      const dest = this.getDestination();
      const now = ctx.currentTime;

      // Crisp dual-tone target lock
      const tones = [587.33, 880.0]; // D5 and A5
      tones.forEach((freq, idx) => {
        const osc = ctx.createOscillator();
        const gain = ctx.createGain();
        const t = now + idx * 0.05;

        osc.type = "sine";
        osc.frequency.setValueAtTime(freq, t);
        osc.frequency.exponentialRampToValueAtTime(freq * 1.25, t + 0.08);

        gain.gain.setValueAtTime(0.001, t);
        gain.gain.linearRampToValueAtTime(0.35, t + 0.015);
        gain.gain.exponentialRampToValueAtTime(0.0001, t + 0.12);

        osc.connect(gain);
        gain.connect(dest);

        osc.start(t);
        osc.stop(t + 0.13);
      });

      // Subtle mechanical shutter click
      this.playCyberClick(2200);
    } catch {
      // Autoplay fallback
    }
  }

  /**
   * Neural Checkpoint Selection / Model Engage Sound
   */
  public playModelEngage() {
    if (this.isMuted) return;
    const ctx = this.getContext();
    if (!ctx) return;

    try {
      const dest = this.getDestination();
      const now = ctx.currentTime;
      const osc = ctx.createOscillator();
      const gain = ctx.createGain();
      const filter = ctx.createBiquadFilter();

      osc.type = "sawtooth";
      osc.frequency.setValueAtTime(440, now);
      osc.frequency.exponentialRampToValueAtTime(880, now + 0.09);

      filter.type = "bandpass";
      filter.frequency.setValueAtTime(1200, now);
      filter.Q.value = 5;

      gain.gain.setValueAtTime(0.001, now);
      gain.gain.linearRampToValueAtTime(0.30, now + 0.02);
      gain.gain.exponentialRampToValueAtTime(0.0001, now + 0.12);

      osc.connect(filter);
      filter.connect(gain);
      gain.connect(dest);

      osc.start(now);
      osc.stop(now + 0.13);
    } catch {
      // Autoplay fallback
    }
  }

  /**
   * Forensic Tab Switch (Image <-> Video)
   */
  public playTabSwitch() {
    if (this.isMuted) return;
    const ctx = this.getContext();
    if (!ctx) return;

    try {
      const dest = this.getDestination();
      const now = ctx.currentTime;
      const osc = ctx.createOscillator();
      const gain = ctx.createGain();

      osc.type = "sine";
      osc.frequency.setValueAtTime(800, now);
      osc.frequency.exponentialRampToValueAtTime(1400, now + 0.06);

      gain.gain.setValueAtTime(0.24, now);
      gain.gain.exponentialRampToValueAtTime(0.001, now + 0.065);

      osc.connect(gain);
      gain.connect(dest);

      osc.start(now);
      osc.stop(now + 0.07);
    } catch {
      // Autoplay fallback
    }
  }

  /**
   * Continuous rhythmic telemetry pulse with supercomputer data chatter while AI inference runs
   * High-impact, clearly audible cyber analysis atmosphere
   */
  public startScanningAmbience() {
    if (this.isMuted) return;
    const ctx = this.getContext();
    if (!ctx) return;

    this.stopScanningAmbience();

    try {
      const dest = this.getDestination();
      const now = ctx.currentTime;

      // 1. Primary modulated cyber scanning oscillator
      const osc = ctx.createOscillator();
      const gain = ctx.createGain();
      const filter = ctx.createBiquadFilter();

      osc.type = "triangle";
      osc.frequency.setValueAtTime(360, now);

      // LFO modulation for pulsating cyber scan
      const lfo = ctx.createOscillator();
      lfo.frequency.setValueAtTime(6.0, now); // 6 Hz rhythmic pulsing
      const lfoGain = ctx.createGain();
      lfoGain.gain.setValueAtTime(160, now);

      lfo.connect(osc.frequency);
      lfo.start(now);

      filter.type = "lowpass";
      filter.frequency.setValueAtTime(1200, now);
      filter.Q.value = 3.5;

      gain.gain.setValueAtTime(0.01, now);
      gain.gain.linearRampToValueAtTime(0.28, now + 0.1);

      osc.connect(filter);
      filter.connect(gain);
      gain.connect(dest);

      osc.start(now);

      // 2. Tactical sub-bass hum
      const sub = ctx.createOscillator();
      const subGain = ctx.createGain();
      sub.type = "sine";
      sub.frequency.setValueAtTime(80, now);
      subGain.gain.setValueAtTime(0.01, now);
      subGain.gain.linearRampToValueAtTime(0.35, now + 0.1);

      sub.connect(subGain);
      subGain.connect(dest);
      sub.start(now);

      this.activeScanOsc = osc;
      this.activeScanSub = sub;
      this.activeScanGain = gain;

      // Periodic high-tech computational telemetry micro-chirps during scan (clearly audible)
      const chatterTimer = setInterval(() => {
        if (!this.activeScanGain) {
          clearInterval(chatterTimer);
          return;
        }
        this.playComputerDataChatter();
      }, 550);

      // Auto-cleanup after 20s if inference completes or times out
      setTimeout(() => clearInterval(chatterTimer), 20000);
    } catch {
      // Audio autoplay policy fallback
    }
  }

  public stopScanningAmbience() {
    if (this.activeScanGain && this.ctx) {
      try {
        this.activeScanGain.gain.exponentialRampToValueAtTime(0.0001, this.ctx.currentTime + 0.08);
        setTimeout(() => {
          this.activeScanOsc?.stop();
          this.activeScanOsc?.disconnect();
          this.activeScanSub?.stop();
          this.activeScanSub?.disconnect();
          this.activeScanGain?.disconnect();
          this.activeScanOsc = null;
          this.activeScanSub = null;
          this.activeScanGain = null;
        }, 100);
      } catch {
        this.activeScanOsc = null;
        this.activeScanSub = null;
        this.activeScanGain = null;
      }
    }
  }

  /**
   * Forensic Verdict Audio Stinger
   * Authentic -> Harmonic dual-tone futuristic confirmation chime with cosmic resolution
   * Manipulated -> Cinematic deep-space security alert with dissonant tritone warble
   */
  public playVerdictAlert(isFake: boolean) {
    this.stopScanningAmbience();
    if (this.isMuted) return;
    const ctx = this.getContext();
    if (!ctx) return;

    try {
      const dest = this.getDestination();
      const now = ctx.currentTime;

      if (!isFake) {
        // AUTHENTIC: High-tech crystalline major triad chime (C6, E6, G6, C7)
        // Shimmering celestial authenticity resolution (LOUD & REVERBERANT)
        const notes = [1046.5, 1318.5, 1567.98, 2093.0];
        notes.forEach((freq, idx) => {
          const osc = ctx.createOscillator();
          const gain = ctx.createGain();
          const noteStart = now + idx * 0.075;

          osc.type = "sine";
          osc.frequency.setValueAtTime(freq, noteStart);

          // Warm harmonic overtone
          const oscHarm = ctx.createOscillator();
          const gainHarm = ctx.createGain();
          oscHarm.type = "triangle";
          oscHarm.frequency.setValueAtTime(freq * 0.5, noteStart);

          gain.gain.setValueAtTime(0.001, noteStart);
          gain.gain.linearRampToValueAtTime(0.46, noteStart + 0.02);
          gain.gain.exponentialRampToValueAtTime(0.0001, noteStart + 0.65);

          gainHarm.gain.setValueAtTime(0.001, noteStart);
          gainHarm.gain.linearRampToValueAtTime(0.24, noteStart + 0.03);
          gainHarm.gain.exponentialRampToValueAtTime(0.0001, noteStart + 0.55);

          osc.connect(gain);
          gain.connect(dest);
          oscHarm.connect(gainHarm);
          gainHarm.connect(dest);

          osc.start(noteStart);
          osc.stop(noteStart + 0.7);
          oscHarm.start(noteStart);
          oscHarm.stop(noteStart + 0.6);
        });
      } else {
        // MANIPULATED: Tense dissonant tritone threat alert with rapid warble & sub-bass punch (HIGH IMPACT)
        const pitches = [880, 1244.5]; // A5 and D#6 (Tritone)
        pitches.forEach((freq) => {
          const osc = ctx.createOscillator();
          const gain = ctx.createGain();

          osc.type = "sawtooth";
          osc.frequency.setValueAtTime(freq, now);
          osc.frequency.linearRampToValueAtTime(freq - 140, now + 0.35);

          const filter = ctx.createBiquadFilter();
          filter.type = "lowpass";
          filter.frequency.setValueAtTime(2800, now);

          gain.gain.setValueAtTime(0.58, now);
          gain.gain.exponentialRampToValueAtTime(0.001, now + 0.45);

          osc.connect(filter);
          filter.connect(gain);
          gain.connect(dest);

          osc.start(now);
          osc.stop(now + 0.47);
        });

        // Sub-bass dread hit
        const sub = ctx.createOscillator();
        const subGain = ctx.createGain();
        sub.type = "sine";
        sub.frequency.setValueAtTime(95, now);
        sub.frequency.exponentialRampToValueAtTime(32, now + 0.35);
        subGain.gain.setValueAtTime(0.70, now);
        subGain.gain.exponentialRampToValueAtTime(0.001, now + 0.38);
        sub.connect(subGain);
        subGain.connect(dest);
        sub.start(now);
        sub.stop(now + 0.40);

        // Secondary alert pulse
        setTimeout(() => {
          if (this.isMuted) return;
          const later = ctx.currentTime;
          const osc2 = ctx.createOscillator();
          const gain2 = ctx.createGain();
          osc2.type = "square";
          osc2.frequency.setValueAtTime(987.77, later); // B5
          gain2.gain.setValueAtTime(0.35, later);
          gain2.gain.exponentialRampToValueAtTime(0.001, later + 0.25);
          osc2.connect(gain2);
          gain2.connect(dest);
          osc2.start(later);
          osc2.stop(later + 0.27);
        }, 180);
      }
    } catch {
      // Audio autoplay policy fallback
    }
  }

  /**
   * Radar sweep audio whoosh
   */
  public playRadarSweep() {
    if (this.isMuted) return;
    const ctx = this.getContext();
    if (!ctx) return;

    try {
      const dest = this.getDestination();
      const now = ctx.currentTime;
      const osc = ctx.createOscillator();
      const gain = ctx.createGain();

      osc.type = "sine";
      osc.frequency.setValueAtTime(180, now);
      osc.frequency.exponentialRampToValueAtTime(880, now + 0.08);
      osc.frequency.exponentialRampToValueAtTime(220, now + 0.16);

      gain.gain.setValueAtTime(0.25, now);
      gain.gain.exponentialRampToValueAtTime(0.001, now + 0.17);

      osc.connect(gain);
      gain.connect(dest);

      osc.start(now);
      osc.stop(now + 0.18);
    } catch {
      // Audio autoplay policy fallback
    }
  }

  /**
   * Dangerous Video Scan Drone
   * High-tension cinematic sub-bass heartbeat + rising cyber warfare tension drone (LOUD & MENACING)
   */
  public playDangerousVideoScan() {
    if (this.isMuted) return;
    const ctx = this.getContext();
    if (!ctx) return;

    try {
      const dest = this.getDestination();
      const now = ctx.currentTime;

      // 1. Heavy tension sub drone
      const drone = ctx.createOscillator();
      const droneGain = ctx.createGain();
      const droneFilter = ctx.createBiquadFilter();

      drone.type = "sawtooth";
      drone.frequency.setValueAtTime(65, now);
      drone.frequency.exponentialRampToValueAtTime(140, now + 1.2);

      droneFilter.type = "lowpass";
      droneFilter.frequency.setValueAtTime(280, now);
      droneFilter.frequency.linearRampToValueAtTime(1100, now + 1.2);
      droneFilter.Q.value = 5;

      droneGain.gain.setValueAtTime(0.001, now);
      droneGain.gain.linearRampToValueAtTime(0.55, now + 0.1);
      droneGain.gain.exponentialRampToValueAtTime(0.001, now + 1.35);

      drone.connect(droneFilter);
      droneFilter.connect(droneGain);
      droneGain.connect(dest);

      drone.start(now);
      drone.stop(now + 1.4);

      // 2. Tactical double heartbeat thump (Deep physical punch)
      [0.0, 0.28, 0.65, 0.95].forEach((offset) => {
        const beatTime = now + offset;
        const sub = ctx.createOscillator();
        const subGain = ctx.createGain();
        sub.type = "sine";
        sub.frequency.setValueAtTime(90, beatTime);
        sub.frequency.exponentialRampToValueAtTime(30, beatTime + 0.2);

        subGain.gain.setValueAtTime(0.75, beatTime);
        subGain.gain.exponentialRampToValueAtTime(0.001, beatTime + 0.22);

        sub.connect(subGain);
        subGain.connect(dest);

        sub.start(beatTime);
        sub.stop(beatTime + 0.24);
      });

      // 3. Menacing high-frequency radar chirps
      this.playComputerDataChatter(now + 0.12);
      this.playComputerDataChatter(now + 0.65);
    } catch {
      // Audio autoplay policy fallback
    }
  }

  /**
   * Massive Cinematic Sub-Bass Braam
   * Iconic sci-fi apocalyptic trailer brass blast (Blade Runner / Inception style)
   * Deep 44Hz -> 26Hz sub rumble + detuned brass sawtooth harmonics
   */
  public playSubBassBraam(duration: number = 1.4) {
    if (this.isMuted) return;
    const ctx = this.getContext();
    if (!ctx) return;

    try {
      const dest = this.getDestination();
      const now = ctx.currentTime;

      // 1. Sub-bass foundation (deep physical rumble)
      const sub = ctx.createOscillator();
      const subGain = ctx.createGain();
      sub.type = "sine";
      sub.frequency.setValueAtTime(55, now);
      sub.frequency.exponentialRampToValueAtTime(26, now + duration);

      subGain.gain.setValueAtTime(0.001, now);
      subGain.gain.linearRampToValueAtTime(0.80, now + 0.04);
      subGain.gain.exponentialRampToValueAtTime(0.0001, now + duration);

      sub.connect(subGain);
      subGain.connect(dest);
      sub.start(now);
      sub.stop(now + duration + 0.05);

      // 2. Distorted Brassy Mid-Low Harmonics (The "Braam" body)
      const brass1 = ctx.createOscillator();
      const brass2 = ctx.createOscillator();
      const brassGain = ctx.createGain();
      const filter = ctx.createBiquadFilter();

      brass1.type = "sawtooth";
      brass1.frequency.setValueAtTime(110, now); // A2
      brass1.frequency.exponentialRampToValueAtTime(82.4, now + duration);

      brass2.type = "sawtooth";
      brass2.frequency.setValueAtTime(112.5, now); // Detuned (+2.5 Hz) for heavy acoustic beating
      brass2.frequency.exponentialRampToValueAtTime(84.0, now + duration);

      filter.type = "lowpass";
      filter.frequency.setValueAtTime(2000, now);
      filter.frequency.exponentialRampToValueAtTime(180, now + duration);
      filter.Q.value = 6.5; // High resonance for aggressive edge

      // Distortion wave shaper
      const shaper = ctx.createWaveShaper();
      const n_samples = 256;
      const curve = new Float32Array(n_samples);
      const deg = Math.PI / 180;
      for (let i = 0; i < n_samples; ++i) {
        const x = (i * 2) / n_samples - 1;
        curve[i] = ((3 + 12) * x * 20 * deg) / (Math.PI + 12 * Math.abs(x));
      }
      shaper.curve = curve;

      brassGain.gain.setValueAtTime(0.001, now);
      brassGain.gain.linearRampToValueAtTime(0.65, now + 0.03);
      brassGain.gain.exponentialRampToValueAtTime(0.0001, now + duration);

      brass1.connect(filter);
      brass2.connect(filter);
      filter.connect(shaper);
      shaper.connect(brassGain);
      brassGain.connect(dest);

      brass1.start(now);
      brass2.start(now);
      brass1.stop(now + duration + 0.05);
      brass2.stop(now + duration + 0.05);
    } catch {
      // Autoplay fallback
    }
  }

  /**
   * Dangerous Emergency Threat Klaxon
   * Harsh dissonant tritone emergency defense siren with rapid rhythmic pulses
   */
  public playHazardKlaxon() {
    if (this.isMuted) return;
    const ctx = this.getContext();
    if (!ctx) return;

    try {
      const dest = this.getDestination();
      const now = ctx.currentTime;

      // Heavy Braam first
      this.playSubBassBraam(1.2);

      // Rapid DEFCON-1 emergency klaxon pulses (two aggressive warbles)
      [0.08, 0.55].forEach((offset) => {
        const t = now + offset;
        const sirenPitches = [932.33, 659.25]; // Bb5 and E5 (dissonant tritone)

        sirenPitches.forEach((freq) => {
          const osc = ctx.createOscillator();
          const gain = ctx.createGain();
          const filter = ctx.createBiquadFilter();

          osc.type = "sawtooth";
          osc.frequency.setValueAtTime(freq, t);
          osc.frequency.linearRampToValueAtTime(freq - 180, t + 0.35);

          filter.type = "lowpass";
          filter.frequency.setValueAtTime(3600, t);
          filter.Q.value = 5;

          gain.gain.setValueAtTime(0.65, t);
          gain.gain.exponentialRampToValueAtTime(0.001, t + 0.38);

          osc.connect(filter);
          filter.connect(gain);
          gain.connect(dest);

          osc.start(t);
          osc.stop(t + 0.4);
        });
      });
    } catch {
      // Autoplay fallback
    }
  }

  /**
   * Timeline Anomaly Ping / Geiger Click
   * Plays when user scrubs to or selects an anomalous deepfake frame
   */
  public playAnomalyPing(prob: number = 0.8) {
    if (this.isMuted) return;
    const ctx = this.getContext();
    if (!ctx) return;

    try {
      const dest = this.getDestination();
      const now = ctx.currentTime;
      const isSevere = prob >= 0.5;

      const osc = ctx.createOscillator();
      const gain = ctx.createGain();

      if (isSevere) {
        osc.type = "sawtooth";
        osc.frequency.setValueAtTime(1480, now);
        osc.frequency.exponentialRampToValueAtTime(440, now + 0.08);

        gain.gain.setValueAtTime(0.45, now);
        gain.gain.exponentialRampToValueAtTime(0.001, now + 0.09);
      } else {
        osc.type = "sine";
        osc.frequency.setValueAtTime(880, now);
        osc.frequency.exponentialRampToValueAtTime(1200, now + 0.05);

        gain.gain.setValueAtTime(0.28, now);
        gain.gain.exponentialRampToValueAtTime(0.001, now + 0.06);
      }

      osc.connect(gain);
      gain.connect(dest);

      osc.start(now);
      osc.stop(now + 0.1);
    } catch {
      // Autoplay fallback
    }
  }

  /**
   * Threshold slider adjust tick
   */
  public playThresholdTick(freqRatio: number = 0.5) {
    if (this.isMuted) return;
    const ctx = this.getContext();
    if (!ctx) return;

    try {
      const dest = this.getDestination();
      const now = ctx.currentTime;
      const osc = ctx.createOscillator();
      const gain = ctx.createGain();

      const freq = 600 + freqRatio * 1200;
      osc.type = "triangle";
      osc.frequency.setValueAtTime(freq, now);

      gain.gain.setValueAtTime(0.22, now);
      gain.gain.exponentialRampToValueAtTime(0.001, now + 0.03);

      osc.connect(gain);
      gain.connect(dest);

      osc.start(now);
      osc.stop(now + 0.035);
    } catch {
      // Audio autoplay policy fallback
    }
  }
}

export const cyberAudio = new CyberAudioEngine();
