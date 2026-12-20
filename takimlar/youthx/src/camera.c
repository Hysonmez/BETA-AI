#define _POSIX_C_SOURCE 200809L
#include <errno.h>
#include <fcntl.h>
#include <poll.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <time.h>
#include <linux/videodev2.h>
#include <unistd.h>

struct buffer {
    void *data;
    size_t length;
};

struct frame_header {
    uint64_t timestamp_ns;
    uint32_t sequence;
    uint32_t size;
};

_Static_assert(sizeof(struct frame_header) == 16, "frame header layout");

static void fail(const char *message) {
    perror(message);
    exit(EXIT_FAILURE);
}

static int device_ioctl(int fd, unsigned long request, void *data) {
    int result;
    do {
        result = ioctl(fd, request, data);
    } while (result < 0 && errno == EINTR);
    return result;
}

static void ioctl_or_fail(int fd, unsigned long request, void *data, const char *message) {
    if (device_ioctl(fd, request, data) < 0) {
        fail(message);
    }
}

static void write_all(const void *data, size_t size) {
    const unsigned char *next = data;
    while (size) {
        ssize_t written = write(STDOUT_FILENO, next, size);
        if (written < 0 && errno == EINTR) {
            continue;
        }
        if (written <= 0) {
            fail("write frame");
        }
        next += written;
        size -= (size_t)written;
    }
}

enum {
    SENSOR_WIDTH = 1920, SENSOR_HEIGHT = 1080, SAMPLE_SIZE = 128,
    PREVIEW_WIDTH = 320, PREVIEW_HEIGHT = 180,
};

static void sample_coordinates(int *coordinates, int count, int start, int length) {
    for (int i = 0; i < count; ++i) {
        coordinates[i] = start + 2 * ((2 * i + 1) * (length / 2) / (2 * count));
    }
}

static long parse_coordinate(const char *argument) {
    char *end;
    errno = 0;
    long value = strtol(argument, &end, 10);
    if (errno || end == argument || *end || value < 0 || value > SENSOR_WIDTH || value % 2) {
        fprintf(stderr, "Invalid ROI coordinate: %s\n", argument);
        exit(EXIT_FAILURE);
    }
    return value;
}

int main(int argc, char **argv) {
    int live = argc == 7 && strcmp(argv[6], "--live") == 0;
    int preview = live || (argc == 7 && strcmp(argv[6], "--preview") == 0);
    if (argc != 6 && !preview) {
        fprintf(stderr, "Usage: %s /dev/video-imx477-cam0 x y width height [--preview|--live]\n", argv[0]);
        return EXIT_FAILURE;
    }
    int x = (int)parse_coordinate(argv[2]), y = (int)parse_coordinate(argv[3]);
    int width = (int)parse_coordinate(argv[4]), height = (int)parse_coordinate(argv[5]);
    if (width < 8 || height < 8 || x + width > SENSOR_WIDTH || y + height > SENSOR_HEIGHT) {
        fprintf(stderr, "ROI exceeds the camera bounds.\n");
        return EXIT_FAILURE;
    }
    int columns[SAMPLE_SIZE], rows[SAMPLE_SIZE];
    sample_coordinates(columns, SAMPLE_SIZE, x, width);
    sample_coordinates(rows, SAMPLE_SIZE, y, height);
    int preview_columns[PREVIEW_WIDTH], preview_rows[PREVIEW_HEIGHT];
    if (preview) {
        sample_coordinates(preview_columns, PREVIEW_WIDTH, x, width);
        sample_coordinates(preview_rows, PREVIEW_HEIGHT, y, height);
    }
    int fd = open(argv[1], O_RDWR | O_NONBLOCK | O_CLOEXEC);
    if (fd < 0) {
        fail("open camera");
    }

    enum v4l2_buf_type type = V4L2_BUF_TYPE_VIDEO_CAPTURE;
    struct v4l2_format format = {.type = type};
    ioctl_or_fail(fd, VIDIOC_G_FMT, &format, "VIDIOC_G_FMT");
    const struct v4l2_pix_format *pixels = &format.fmt.pix;
    const uint32_t frame_size = 1920U * 1080U * 2U;
    if (pixels->width != 1920 || pixels->height != 1080 ||
        pixels->pixelformat != V4L2_PIX_FMT_SRGGB12 || pixels->bytesperline != 3840) {
        fprintf(stderr, "Expected 1920x1080 RG12. Check gemstone-imx477.service.\n");
        return EXIT_FAILURE;
    }
    struct v4l2_requestbuffers request = {
        .count = 4, .type = type, .memory = V4L2_MEMORY_MMAP,
    };
    ioctl_or_fail(fd, VIDIOC_REQBUFS, &request, "VIDIOC_REQBUFS");
    struct buffer buffers[4] = {0};
    if (request.count < 2 || request.count > 4) {
        fprintf(stderr, "Unexpected V4L2 buffer count %u\n", request.count);
        return EXIT_FAILURE;
    }
    for (uint32_t index = 0; index < request.count; ++index) {
        struct v4l2_buffer buf = {.type = type, .memory = V4L2_MEMORY_MMAP, .index = index};
        ioctl_or_fail(fd, VIDIOC_QUERYBUF, &buf, "VIDIOC_QUERYBUF");
        buffers[index].length = buf.length;
        buffers[index].data = mmap(NULL, buf.length, PROT_READ | PROT_WRITE, MAP_SHARED,
                                   fd, buf.m.offset);
        if (buffers[index].data == MAP_FAILED) {
            fail("mmap camera buffer");
        }
        ioctl_or_fail(fd, VIDIOC_QBUF, &buf, "VIDIOC_QBUF");
    }
    ioctl_or_fail(fd, VIDIOC_STREAMON, &type, "VIDIOC_STREAMON");

    uint16_t sample[SAMPLE_SIZE][SAMPLE_SIZE];
    uint16_t color[PREVIEW_HEIGHT][PREVIEW_WIDTH][3];
    struct pollfd camera = {.fd = fd, .events = POLLIN};
    for (;;) {
        int ready = poll(&camera, 1, 1200);
        if (ready < 0 && errno == EINTR) {
            continue;
        }
        if (ready <= 0 || (camera.revents & (POLLERR | POLLHUP | POLLNVAL))) {
            fprintf(stderr, "Camera timed out or disconnected.\n");
            return EXIT_FAILURE;
        }
        struct v4l2_buffer buf = {.type = type, .memory = V4L2_MEMORY_MMAP};
        if (device_ioctl(fd, VIDIOC_DQBUF, &buf) < 0) {
            if (errno == EAGAIN) {
                continue;
            }
            fail("VIDIOC_DQBUF");
        }
        // Drain a bounded backlog before doing any expensive DMA reads.
        for (unsigned i = 1; live && i < request.count - 1; ++i) {
            struct v4l2_buffer next = {.type = type, .memory = V4L2_MEMORY_MMAP};
            if (device_ioctl(fd, VIDIOC_DQBUF, &next) < 0) {
                if (errno == EAGAIN) break;
                fail("VIDIOC_DQBUF");
            }
            ioctl_or_fail(fd, VIDIOC_QBUF, &buf, "VIDIOC_QBUF");
            buf = next;
        }
        if (buf.index >= request.count) {
            fprintf(stderr, "Invalid V4L2 buffer index.\n");
            return EXIT_FAILURE;
        }
        if (!(buf.flags & V4L2_BUF_FLAG_ERROR) && buf.bytesused >= frame_size &&
            buffers[buf.index].length >= frame_size) {
            if ((buf.flags & V4L2_BUF_FLAG_TIMESTAMP_MASK) != V4L2_BUF_FLAG_TIMESTAMP_MONOTONIC) {
                fprintf(stderr, "Camera did not provide a monotonic capture timestamp.\n");
                return EXIT_FAILURE;
            }
            struct frame_header header = {
                .timestamp_ns = (uint64_t)buf.timestamp.tv_sec * 1000000000ULL +
                                (uint64_t)buf.timestamp.tv_usec * 1000ULL,
                .sequence = buf.sequence,
                .size = (live ? 0 : sizeof(sample)) + (preview ? sizeof(color) : 0),
            };
            const uint16_t *bayer = buffers[buf.index].data;
            for (int row = 0; !live && row < SAMPLE_SIZE; ++row) {
                const uint16_t *upper = &bayer[rows[row] * SENSOR_WIDTH];
                const uint16_t *lower = upper + SENSOR_WIDTH;
                for (int col = 0; col < SAMPLE_SIZE; ++col) {
                    int px = columns[col];
                    sample[row][col] = (uint16_t)((upper[px + 1] + lower[px]) / 2);
                }
            }
            if (preview) {
                // Read consecutive scanlines in bursts instead of scattered
                // 16-bit reads from the uncached mapping on the Gemstone.
                _Alignas(64) uint16_t pair[2 * SENSOR_WIDTH];
                for (int row = 0; row < PREVIEW_HEIGHT; ++row) {
                    const uint16_t *upper = &bayer[preview_rows[row] * SENSOR_WIDTH];
                    if (live) {
                        memcpy(pair, upper, sizeof(pair));
                        upper = pair;
                    }
                    const uint16_t *lower = upper + SENSOR_WIDTH;
                    for (int col = 0; col < PREVIEW_WIDTH; ++col) {
                        const int px = preview_columns[col];
                        color[row][col][0] = upper[px];
                        color[row][col][1] = (uint16_t)((upper[px + 1] + lower[px]) / 2);
                        color[row][col][2] = lower[px + 1];
                    }
                }
            }
            // Release the buffer before a full pipe can block this producer.
            ioctl_or_fail(fd, VIDIOC_QBUF, &buf, "VIDIOC_QBUF");
            write_all(&header, sizeof(header));
            if (!live) write_all(sample, sizeof(sample));
            if (preview) write_all(color, sizeof(color));
            continue;
        }
        ioctl_or_fail(fd, VIDIOC_QBUF, &buf, "VIDIOC_QBUF");
    }
}
