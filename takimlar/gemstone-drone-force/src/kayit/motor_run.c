/*
 * motor_run.c - drive the X500's four ESCs from the T3 Gemstone O1 PWM pins for bench (ground) tests, with no flight
 * controller. Run it next to imu_record; it logs every command with a CLOCK_MONOTONIC time stamp (same clock as
 * imu_record) so each IMU sample can be given the throttle it was recorded at.
 *
 *   sudo ./motor_run -o 1210_saglam_m0_g30-45-60_r1.cmd.csv -p 30,45,60 -t 20
 *   sudo ./motor_run --stop          # sets every channel to idle and switches it off (use from a second shell)
 *
 * Wiring (O1 40-pin header, physical numbers; ESC lead: white = signal, black = ground):
 *   M1 -> pin 32 (GPIO12, ECAP0)   M2 -> pin 33 (GPIO13, EPWM1 B)   M3 -> pin 36 (GPIO16, ECAP1)
 *   M4 -> pin 12 (GPIO18, ECAP2)   all four black wires -> a GND pin (30, 34 or 39)
 * Overlays needed in /boot/uEnv.txt: pwm-ecap0-gpio12, pwm-ecap1-gpio16, pwm-ecap2-gpio18, pwm-epwm1-gpio13.
 *
 * Options: -o command log (CSV)   -p throttle steps in percent (default 30)   -t seconds per step (default 20)
 *          -m motors to spin, e.g. 1234 or 13 (default 1234)   -f PWM rate in Hz (default 400)
 *          -r ramp seconds between steps (default 2)   -n no prompt (start without waiting for ENTER)
 *          -P pins for M1..M4 (default GPIO12,GPIO13,GPIO16,GPIO18; alternatives GPIO6 = pin 31, GPIO5 = pin 29)
 *          -R "command" run this (e.g. imu_record ...) after ENTER, 2 s before the first ramp, and wait for it at the end
 * The idle signal is held for 3 s after ENTER in every case, so the ESCs see a valid zero throttle before any ramp.
 * Throttle is a percentage of the 1000-2000 us range: 30 % = 1300 us. Idle = 1000 us.
 *
 * Safety (keep the battery lead where it can be pulled without reaching past the propellers):
 *   - a guardian process (o1_safe.c) sets every channel to the idle pulse if this program dies in any way (crash,
 *     kill -9): a Linux PWM channel would otherwise keep its last duty cycle and the motors would keep spinning;
 *   - throttle is capped at 65 % (MAX_PCT) and every run at 180 s in total;
 *   - motors never jump: every change is a ramp; Ctrl-C, SIGTERM or a write error ramps down fast and goes to idle;
 *   - the motors start only after ENTER, once the ESCs have finished their arming beeps.
 */
#define _GNU_SOURCE
#include <errno.h>
#include <math.h>
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/wait.h>
#include <time.h>
#include <unistd.h>

#include "o1_pwm.h"
#include "o1_safe.h"

#define MAX_PCT 65.0
#define MAX_TOTAL_S 180.0
#define IDLE_US 1000.0
#define FULL_US 2000.0
#define TICK_MS 10

static const char *PINS[4] = {"GPIO12", "GPIO13", "GPIO16", "GPIO18"};
static char pin_buf[64];
static volatile sig_atomic_t stop_flag = 0;
static int handles[4] = {-1, -1, -1, -1};
static double hz = 400.0;
static FILE *cmdlog = NULL;

static void on_signal(int s) { (void)s; stop_flag = 1; }

static double now_s(void)
{
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec + t.tv_nsec * 1e-9;
}

static long long now_ns(void)
{
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return (long long)t.tv_sec * 1000000000LL + t.tv_nsec;
}

/* sets the pulse width on the chosen motors (others stay at idle); returns 0 or a negative error */
static int set_us(const int on[4], double us, const char *phase)
{
    int rc = 0;
    for (int i = 0; i < 4; i++) {
        double u = on[i] ? us : IDLE_US;
        int r = o1_pwm_set(handles[i], u * 1e-6 * hz);
        if (r != 0) rc = r;
    }
    if (cmdlog) fprintf(cmdlog, "%lld,%.1f,%s\n", now_ns(), us, phase);
    return rc;
}

static double pct_to_us(double pct) { return IDLE_US + (FULL_US - IDLE_US) * pct / 100.0; }

/* moves from `from` to `to` (us) in `secs`; returns the last value reached (stops early on a signal) */
static double ramp(const int on[4], double from, double to, double secs, const char *phase, int ignore_stop)
{
    int n = secs > 0 ? (int)(secs * 1000 / TICK_MS) : 1;
    double u = from;
    for (int k = 1; k <= n; k++) {
        if (stop_flag && !ignore_stop) return u;
        u = from + (to - from) * k / n;
        if (set_us(on, u, phase) != 0) { stop_flag = 1; if (!ignore_stop) return u; }
        usleep(TICK_MS * 1000);
    }
    return u;
}

static void close_all(void)
{
    for (int i = 0; i < 4; i++) {
        if (handles[i] >= 0) {
            o1_pwm_set(handles[i], IDLE_US * 1e-6 * hz);
            usleep(50000);
            o1_pwm_close(handles[i]);
            handles[i] = -1;
        }
    }
}

int main(int argc, char **argv)
{
    const char *out = NULL, *steps = "30", *motors = "1234", *rec_cmd = NULL;
    pid_t rec_pid = -1;
    double step_s = 20.0, ramp_s = 2.0, pct[16];
    int nsteps = 0, prompt = 1, on[4] = {0, 0, 0, 0}, opt;

    if (o1_safe_start() != 0) { fprintf(stderr, "cannot start the safe-stop guardian\n"); return 1; }
    if (argc > 1 && strcmp(argv[1], "--stop") == 0) {
        for (int i = 0; i < 4; i++) handles[i] = o1_pwm_open(PINS[i], hz, IDLE_US * 1e-6 * hz);
        close_all();
        puts("all channels at idle and switched off");
        return 0;
    }
    while ((opt = getopt(argc, argv, "o:p:t:m:f:r:nR:P:")) != -1) {
        switch (opt) {
        case 'o': out = optarg; break;
        case 'p': steps = optarg; break;
        case 't': step_s = atof(optarg); break;
        case 'm': motors = optarg; break;
        case 'f': hz = atof(optarg); break;
        case 'r': ramp_s = atof(optarg); break;
        case 'n': prompt = 0; break;
        case 'R': rec_cmd = optarg; break;
        case 'P': {
            snprintf(pin_buf, sizeof pin_buf, "%s", optarg);
            int k = 0;
            for (char *tok = strtok(pin_buf, ","); tok && k < 4; tok = strtok(NULL, ",")) PINS[k++] = tok;
            if (k != 4) { fprintf(stderr, "-P needs four pins, e.g. GPIO12,GPIO13,GPIO6,GPIO5\n"); return 2; }
            break;
        }
        default: fprintf(stderr, "see the comment at the top of motor_run.c\n"); return 2;
        }
    }
    if (!out) { fprintf(stderr, "usage: motor_run -o log.cmd.csv [-p 30,45,60] [-t 20] [-m 1234]\n"); return 2; }
    for (char *s = strdup(steps), *tok = strtok(s, ","); tok && nsteps < 16; tok = strtok(NULL, ",")) {
        pct[nsteps] = atof(tok);
        if (!(pct[nsteps] >= 0) || pct[nsteps] > MAX_PCT) {
            fprintf(stderr, "throttle %s %% outside 0..%.0f %%\n", tok, MAX_PCT);
            return 2;
        }
        nsteps++;
    }
    for (const char *c = motors; *c; c++) {
        if (*c < '1' || *c > '4') { fprintf(stderr, "-m takes motor numbers 1-4\n"); return 2; }
        on[*c - '1'] = 1;
    }
    double total = nsteps * (step_s + ramp_s) + ramp_s;
    if (step_s <= 0 || ramp_s < 0.5 || total > MAX_TOTAL_S || hz < 50 || hz > 490) {
        fprintf(stderr, "need step > 0 s, ramp >= 0.5 s, total <= %.0f s (now %.0f), rate 50-490 Hz\n", MAX_TOTAL_S, total);
        return 2;
    }

    struct sigaction sa;
    memset(&sa, 0, sizeof sa);
    sa.sa_handler = on_signal;
    sigaction(SIGINT, &sa, NULL);
    sigaction(SIGTERM, &sa, NULL);
    sigaction(SIGHUP, &sa, NULL);

    for (int i = 0; i < 4; i++) {
        handles[i] = o1_pwm_open(PINS[i], hz, IDLE_US * 1e-6 * hz);
        if (handles[i] >= 0 && o1_pwm_set_safe(handles[i], IDLE_US * 1e-6 * hz) != 0) {
            fprintf(stderr, "cannot register the idle pulse of %s with the guardian\n", PINS[i]);
            close_all();
            return 1;
        }
        if (handles[i] < 0) {
            fprintf(stderr, "cannot open PWM on %s (%d): is its overlay enabled and are you root?\n", PINS[i], handles[i]);
            close_all();
            return 1;
        }
    }
    cmdlog = fopen(out, "w");
    if (!cmdlog) { fprintf(stderr, "cannot write %s (%s)\n", out, strerror(errno)); close_all(); return 1; }
    fprintf(cmdlog, "# motor_run: motors %s, steps %s %%, %.1f s per step, ramp %.1f s, %.0f Hz; t_ns = CLOCK_MONOTONIC\n",
            motors, steps, step_s, ramp_s, hz);
    fprintf(cmdlog, "t_ns,pulse_us,phase\n");
    set_us(on, IDLE_US, "idle");

    if (prompt) {
        printf("Idle signal (1000 us) is on. Connect the battery, wait for the ESC arming beeps, stand clear,\n"
               "then press ENTER to start (Ctrl-C to quit without spinning).\n");
        fflush(stdout);
        int c;
        while (!stop_flag && (c = getchar()) != '\n' && c != EOF) {
        }
    }
    if (rec_cmd && !stop_flag) {
        rec_pid = fork();
        if (rec_pid == 0) {
            execl("/bin/sh", "sh", "-c", rec_cmd, (char *)NULL);
            _exit(127);
        }
        if (rec_pid < 0) { fprintf(stderr, "cannot start the recorder\n"); stop_flag = 1; }
    }
    for (double end = now_s() + 3.0; !stop_flag && now_s() < end;) {   /* idle hold: ESC arming + recorder pre-roll */
        set_us(on, IDLE_US, "idle");
        usleep(100 * 1000);
    }
    double u = IDLE_US, t0 = now_s();
    for (int k = 0; k < nsteps && !stop_flag; k++) {
        double target = pct_to_us(pct[k]);
        u = ramp(on, u, target, ramp_s, "ramp", 0);
        char phase[24];
        snprintf(phase, sizeof phase, "hold%.0f", pct[k]);
        double end = now_s() + step_s;
        printf("step %d/%d: %.0f %% (%.0f us) for %.0f s\n", k + 1, nsteps, pct[k], target, step_s);
        fflush(stdout);
        while (!stop_flag && now_s() < end) {
            if (set_us(on, target, phase) != 0) stop_flag = 1;
            usleep(100 * 1000);
        }
        if (now_s() - t0 > MAX_TOTAL_S) stop_flag = 1;
    }
    if (stop_flag) printf("stopping\n");
    ramp(on, u, IDLE_US, stop_flag ? 0.5 : ramp_s, "down", 1);
    set_us(on, IDLE_US, "idle");
    fclose(cmdlog);
    cmdlog = NULL;
    close_all();
    if (rec_pid > 0) {
        int st = 0;
        printf("waiting for the recorder to finish\n");
        fflush(stdout);
        waitpid(rec_pid, &st, 0);
        if (!WIFEXITED(st) || WEXITSTATUS(st) != 0) fprintf(stderr, "recorder ended with status %d\n", st);
    }
    printf("done: motors at idle, PWM off. Log: %s\n", out);
    return stop_flag ? 3 : 0;
}
