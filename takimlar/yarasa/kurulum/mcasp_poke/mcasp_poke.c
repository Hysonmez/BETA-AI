// SPDX-License-Identifier: MIT
/*
 * mcasp_poke - T3 Gemstone O1'de McASP AUXCLK yolunu acar ve bring-up icin
 * denetleyici register'larini debugfs'e acar.
 *
 * simple-audio-card, CPU DAI'e saat secimini her zaman MCASP_CLK_HCLK_AHCLK
 * olarak bildirir; davinci-mcasp bu durumda AHCLKXE bitini siler ve BCLK
 * bolucusunu AHCLKX pininden gelecek harici MCLK'e baglar. O1'de bu pin 40-pin
 * basliga cikarilmamistir: bolucuye saat girmez, RX FIFO bos kalir ve her kayit
 * -EIO ile zaman asimina ugrar. AHCLKXE/AHCLKRE bitlerini set etmek dahili
 * fonksiyonel saati (AUXCLK) secer; bu kartin ihtiyac duydugu mod budur.
 *
 * Surucu bu kart icin set_sysclk cagirmadigi icin bitler bir kez yazildiktan
 * sonra kalir; surucunun runtime PM baglam kaydi da bu degerleri korur.
 *
 * Poke islemi gecikmeli bir work item'dan calisir, cunku ASoC karti bu modulden
 * sonra probe eder. debugfs uzerinden istege bagli olarak tekrarlanabilir:
 *
 *   echo 1 > /sys/kernel/debug/yarasa/poke      # saat secimini yeniden uygula
 *   cat  /sys/kernel/debug/yarasa/dump          # register dokumu
 *   echo 0x180b0 > /sys/kernel/debug/yarasa/rxfmt   # RXFMT'e yaz
 *   echo "0x1008 0x10401" > /sys/kernel/debug/yarasa/reg  # offset deger yaz
 */

#include <linux/debugfs.h>
#include <linux/io.h>
#include <linux/module.h>
#include <linux/platform_device.h>
#include <linux/pm_runtime.h>
#include <linux/seq_file.h>
#include <linux/uaccess.h>
#include <linux/workqueue.h>

#define MCASP_NAME	"2b00000.audio-controller"
#define MCASP_PHYS	0x02b00000UL

#define MCASP_PDIR	0x14
#define MCASP_GBLCTL	0x44
#define MCASP_RXMASK	0x64
#define MCASP_RXFMT	0x68
#define MCASP_RXFMCTL	0x6c
#define MCASP_ACLKRCTL	0x70
#define MCASP_AHCLKRCTL	0x74
#define MCASP_RXTDM	0x78
#define MCASP_RXSTAT	0x80
#define MCASP_REVTCTL	0x8c
#define MCASP_ACLKXCTL	0xb0
#define MCASP_AHCLKXCTL	0xb4

/* Audio FIFO (AFIFO) register penceresi, bu SoC'ta V3 yerlesimi */
#define MCASP_WFIFOCTL	0x1000
#define MCASP_WFIFOSTS	0x1004
#define MCASP_RFIFOCTL	0x1008
#define MCASP_RFIFOSTS	0x100c

#define AHCLKX_EN	BIT(15)
#define AHCLKR_EN	BIT(15)
#define PDIR_AHCLKX	BIT(27)

#define POKE_RETRIES	20
#define MCASP_WINDOW	0x2000

static struct platform_device *mcasp_pdev;
static struct dentry *yarasa_dir;
static struct delayed_work poke_work;
static int retries;

static int do_poke(void)
{
	void __iomem *base;
	u32 a, b, c;

	if (!mcasp_pdev)
		return -ENODEV;

	base = ioremap(MCASP_PHYS, MCASP_WINDOW);
	if (!base)
		return -ENOMEM;

	a = readl(base + MCASP_AHCLKXCTL);
	b = readl(base + MCASP_AHCLKRCTL);
	c = readl(base + MCASP_PDIR);

	writel(a | AHCLKX_EN, base + MCASP_AHCLKXCTL);
	writel(b | AHCLKR_EN, base + MCASP_AHCLKRCTL);
	writel(c | PDIR_AHCLKX, base + MCASP_PDIR);

	pr_info("yarasa_poke: AHCLKXCTL %08x->%08x AHCLKRCTL %08x->%08x PDIR %08x->%08x\n",
		a, readl(base + MCASP_AHCLKXCTL),
		b, readl(base + MCASP_AHCLKRCTL),
		c, readl(base + MCASP_PDIR));

	iounmap(base);
	return 0;
}

static void poke_work_fn(struct work_struct *work)
{
	struct device *dev;

	if (!mcasp_pdev) {
		dev = bus_find_device_by_name(&platform_bus_type, NULL, MCASP_NAME);
		if (!dev) {
			if (++retries < POKE_RETRIES)
				schedule_delayed_work(&poke_work, 2 * HZ);
			else
				pr_err("yarasa_poke: %s bulunamadi\n", MCASP_NAME);
			return;
		}
		mcasp_pdev = to_platform_device(dev);
	}

	pm_runtime_get_sync(&mcasp_pdev->dev);
	do_poke();
	pm_runtime_put(&mcasp_pdev->dev);
}

static ssize_t poke_write(struct file *file, const char __user *ubuf,
			  size_t count, loff_t *ppos)
{
	if (!mcasp_pdev)
		return -ENODEV;
	pm_runtime_get_sync(&mcasp_pdev->dev);
	do_poke();
	pm_runtime_put(&mcasp_pdev->dev);
	return count;
}

static ssize_t rxfmt_write(struct file *file, const char __user *ubuf,
			   size_t count, loff_t *ppos)
{
	char buf[32];
	unsigned int val;
	void __iomem *base;
	size_t n = min(count, sizeof(buf) - 1);

	if (!mcasp_pdev)
		return -ENODEV;
	if (copy_from_user(buf, ubuf, n))
		return -EFAULT;
	buf[n] = 0;
	if (kstrtouint(buf, 0, &val))
		return -EINVAL;

	pm_runtime_get_sync(&mcasp_pdev->dev);
	base = ioremap(MCASP_PHYS, MCASP_WINDOW);
	if (base) {
		writel(val, base + MCASP_RXFMT);
		pr_info("yarasa_poke: RXFMT <- %08x (simdi %08x)\n", val,
			readl(base + MCASP_RXFMT));
		iounmap(base);
	}
	pm_runtime_put(&mcasp_pdev->dev);
	return count;
}

static ssize_t reg_write(struct file *file, const char __user *ubuf,
			 size_t count, loff_t *ppos)
{
	char buf[64];
	unsigned int off, val;
	void __iomem *base;
	size_t n = min(count, sizeof(buf) - 1);

	if (!mcasp_pdev)
		return -ENODEV;
	if (copy_from_user(buf, ubuf, n))
		return -EFAULT;
	buf[n] = 0;
	if (sscanf(buf, "%x %x", &off, &val) != 2 || off >= MCASP_WINDOW - 4)
		return -EINVAL;

	pm_runtime_get_sync(&mcasp_pdev->dev);
	base = ioremap(MCASP_PHYS, MCASP_WINDOW);
	if (base) {
		u32 old = readl(base + off);

		writel(val, base + off);
		pr_info("yarasa_poke: reg[%03x] %08x -> %08x (yazilan %08x)\n", off,
			old, readl(base + off), val);
		iounmap(base);
	}
	pm_runtime_put(&mcasp_pdev->dev);
	return count;
}

static const struct file_operations rxfmt_fops = {
	.owner = THIS_MODULE,
	.write = rxfmt_write,
	.open = simple_open,
};

static const struct file_operations reg_fops = {
	.owner = THIS_MODULE,
	.write = reg_write,
	.open = simple_open,
};

static const struct file_operations poke_fops = {
	.owner = THIS_MODULE,
	.write = poke_write,
	.open = simple_open,
};

static const struct {
	const char *name;
	u32 off;
} mcasp_regs[] = {
	{ "PDIR", MCASP_PDIR },
	{ "GBLCTL", MCASP_GBLCTL },
	{ "RXMASK", MCASP_RXMASK },
	{ "RXFMT", MCASP_RXFMT },
	{ "RXFMCTL", MCASP_RXFMCTL },
	{ "ACLKRCTL", MCASP_ACLKRCTL },
	{ "AHCLKRCTL", MCASP_AHCLKRCTL },
	{ "RXTDM", MCASP_RXTDM },
	{ "RXSTAT", MCASP_RXSTAT },
	{ "REVTCTL", MCASP_REVTCTL },
	{ "ACLKXCTL", MCASP_ACLKXCTL },
	{ "AHCLKXCTL", MCASP_AHCLKXCTL },
	{ "WFIFOCTL", MCASP_WFIFOCTL },
	{ "WFIFOSTS", MCASP_WFIFOSTS },
	{ "RFIFOCTL", MCASP_RFIFOCTL },
	{ "RFIFOSTS", MCASP_RFIFOSTS },
};

static int dump_show(struct seq_file *m, void *unused)
{
	void __iomem *base;
	int i;

	if (!mcasp_pdev)
		return -ENODEV;

	pm_runtime_get_sync(&mcasp_pdev->dev);
	base = ioremap(MCASP_PHYS, MCASP_WINDOW);
	if (!base) {
		pm_runtime_put(&mcasp_pdev->dev);
		return -ENOMEM;
	}

	for (i = 0; i < ARRAY_SIZE(mcasp_regs); i++)
		seq_printf(m, "%-10s %08x\n", mcasp_regs[i].name,
			   readl(base + mcasp_regs[i].off));

	iounmap(base);
	pm_runtime_put(&mcasp_pdev->dev);
	return 0;
}

static int dump_open(struct inode *inode, struct file *file)
{
	return single_open(file, dump_show, NULL);
}

static const struct file_operations dump_fops = {
	.owner = THIS_MODULE,
	.open = dump_open,
	.read = seq_read,
	.llseek = seq_lseek,
	.release = single_release,
};

static int __init yarasa_poke_init(void)
{
	yarasa_dir = debugfs_create_dir("yarasa", NULL);
	if (!IS_ERR_OR_NULL(yarasa_dir)) {
		debugfs_create_file("poke", 0200, yarasa_dir, NULL, &poke_fops);
		debugfs_create_file("dump", 0400, yarasa_dir, NULL, &dump_fops);
		debugfs_create_file("rxfmt", 0200, yarasa_dir, NULL, &rxfmt_fops);
		debugfs_create_file("reg", 0200, yarasa_dir, NULL, &reg_fops);
	}

	INIT_DELAYED_WORK(&poke_work, poke_work_fn);
	schedule_delayed_work(&poke_work, 3 * HZ);
	pr_info("yarasa_poke: yuklendi\n");
	return 0;
}

static void __exit yarasa_poke_exit(void)
{
	cancel_delayed_work_sync(&poke_work);
	debugfs_remove_recursive(yarasa_dir);
	if (mcasp_pdev)
		put_device(&mcasp_pdev->dev);
	pr_info("yarasa_poke: kaldirildi\n");
}

module_init(yarasa_poke_init);
module_exit(yarasa_poke_exit);

MODULE_LICENSE("GPL");
MODULE_DESCRIPTION("T3 Gemstone O1'de McASP AUXCLK yolunu acar");
