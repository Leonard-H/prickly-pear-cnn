# Packages ####
library(dplyr)
library(ggplot2)
library(tidyr)
library(cowplot)
library(viridis)
library(RColorBrewer)
library(grid)
library(ggh4x)

# Colour palette ####
#colpal <- viridis(6, option = "mako", direction = -1, begin = 0.1, end = 0.9)
#colpal <- brewer.pal(7, "YlGnBu")
#colpal <- colpal[2:7]
#colpal <- c("#CBEBB4", "#9AD7B8", "#67C4BE", "#2EA3C2", "#2163AA", "#1F2F86")
colpal <- brewer.pal(7, "YlOrRd")
colpal <- colpal[2:7]
colapha <- 1 # Transparency

# Load data ####
setwd("C:/temp/entropy_tables")
df1 <- read.csv("all_model_entropy_accuracy_summary.csv")
df2 <- read.csv("all_model_entropy_accuracy_summary_5_bins_3seeds.csv")

# Format data ####
df2_split <- df2 %>% pivot_longer(-1) %>%
  separate(value,
           into = c("mean", "SE"),
           sep = "\\s*\\+/-\\s*",
           convert = TRUE) %>%
  pivot_wider(names_from = name,
              values_from = c(mean, SE),
              names_glue = "{name}{ifelse(.value == 'SE', '_SE', '')}")


df2_long <- df2_split %>%
  pivot_longer(
    cols = -Metric,
    names_to = "name",
    values_to = "accuracy"
  ) %>%
  mutate(
    val = ifelse(grepl("_SE$", name), "SE", "mean"),
    model = sub("_SE$", "", name)
  ) %>%
  select(Metric, model, val, accuracy)

df2_mean <- df2_long %>% filter(val == "mean")
df2_SE <- df2_long %>% filter(val == "SE")


# Experiment 1 ####
df2_mean_exp1 <- df2_mean %>% filter(grepl("X17", model))
df2_SE_exp1 <- df2_SE %>% filter(grepl("X17", model))

df2_SE_exp1$accuracy_SE <- df2_SE_exp1$accuracy
df2_SE_exp1 <- df2_SE_exp1 %>% select(Metric, model, accuracy_SE)

df2_exp1 <- merge(df2_mean_exp1, df2_SE_exp1)
df2_exp1 <- df2_exp1 %>% select(-val)
df2_exp1 <- df2_exp1 %>%
  tidyr::extract(
    model,
    into = c(NA, "pretrained", "gt"),
    regex = "^([^_]+)_([^_]+)_([^_]+)$"
  ) %>%
  mutate(gt = as.numeric(gt))
df2_exp1 <- df2_exp1 %>% filter(Metric != "Overall Accuracy")
df2_exp1$Metric <- sub("^Bin \\d+\\s*", "", df2_exp1$Metric)

df2_exp1$Metric <- paste("Entropy", df2_exp1$Metric)

df2_exp1$gt <- factor(df2_exp1$gt, levels = c(100, 90, 66))


p1 <- ggplot(df2_exp1, aes(x = factor(gt), y = accuracy, fill = pretrained)) +
  geom_col(position = position_dodge(width = 0.9), width = 0.8, alpha = colapha) +
  geom_errorbar(
    aes(ymin = accuracy - accuracy_SE,
        ymax = accuracy + accuracy_SE),
    position = position_dodge(width = 0.9),
    width = 0.2) +
  facet_wrap(~ Metric, nrow = 1) +
  scale_colour_manual(
    values = c(np = colpal[1],
               p =  colpal[2]),
    guide = "none") +
  scale_fill_manual(
    values = c(np = colpal[1],
               p =  colpal[2]),
    labels = c(np = "Not pretrained",
               p = "Imagenet")) +
  labs(x = "Training label agreement threshold (%)",
    y = "Accuracy ± SE",
    fill = "Pretraining") +
  coord_cartesian(ylim = c(0.4, 1)) +
  theme_bw()
p1

setwd("C:/temp/entropy_tables")
ggsave2(p1,
        filename = "plot_test1a.jpg",
        dpi = 600,
        width = 21,
        height = 5,
        units = "cm",
        scale = 1.3)

# Experiment 2 ####
df2_mean_exp2 <- df2_mean %>% filter(!grepl("X17", model))
df2_SE_exp2 <- df2_SE %>% filter(!grepl("X17", model))

df2_SE_exp2$accuracy_SE <- df2_SE_exp2$accuracy
df2_SE_exp2 <- df2_SE_exp2 %>% select(Metric, model, accuracy_SE)

df2_exp2 <- merge(df2_mean_exp2, df2_SE_exp2)
df2_exp2 <- df2_exp2 %>% select(-val)

df2_exp2 <- df2_exp2 %>%
  mutate(
    pretrained = sub("^.*from\\.([^.]+)\\..*$", "\\1", model),
    Serengeti_trained = sub("^.*serengeti([0-9]+).*$", "\\1", model),
    gt = sub(".*_([^_.]+)\\..*$", "\\1", model)
  ) %>%
  mutate(
    Serengeti_trained = as.numeric(Serengeti_trained),
    gt = as.numeric(gt)
  )

df2_exp2 <- df2_exp2 %>%
  mutate(
    pretrained = factor(pretrained, levels = c("np", "p")),
    Serengeti_trained = factor(Serengeti_trained, levels = c(66, 100)),
    gt = factor(gt, levels = c(100, 90, 66)))

df2_exp2$treatment <- interaction(df2_exp2$pretrained, df2_exp2$Serengeti_trained)
df2_exp2 <- df2_exp2 %>% mutate(treatment = factor(treatment, levels = c("np.100", "np.66", "p.100", "p.66")))

df2_exp2 <- df2_exp2 %>% filter(Metric != "Overall Accuracy")

df2_exp2$Metric <- sub("^Bin \\d+\\s*", "", df2_exp2$Metric)

df2_exp2$Metric <- paste("Entropy", df2_exp2$Metric)


p2 <- ggplot(df2_exp2, aes(x = factor(gt), y = accuracy, fill = treatment)) +
  geom_col(position = position_dodge(width = 0.9), width = 0.8, alpha = colapha) +
  geom_errorbar(
    aes(ymin = accuracy - accuracy_SE,
        ymax = accuracy + accuracy_SE),
    position = position_dodge(width = 0.9),
    width = 0.2) +
  facet_wrap(~ Metric, nrow = 1) +
  scale_colour_manual(
    values = c(np.100 = colpal[3],
               np.66 = colpal[4],
               p.100 = colpal[5],
               p.66 = colpal[6]),
    guide = "none") +
  scale_fill_manual(
    values = c(np.100 = colpal[3],
               np.66 = colpal[4],
               p.100 = colpal[5],
               p.66 = colpal[6]),
    labels = c(np.100 = "100% Serengeti",
               np.66 = "66% Serengeti",
               p.100 = "ImageNet & \n100% Serengeti",
               p.66 = "ImageNet & \n66% Serengeti")) +
  labs(x = "Training label agreement threshold (%)",
       y = "Accuracy ± SE",
       fill = "Pretraining") +
  coord_cartesian(ylim = c(0.4, 1)) +
  theme_bw()
p2

setwd("C:/temp/entropy_tables")
ggsave2(p2,
        filename = "plot_test2.jpg",
        dpi = 600,
        width = 21,
        height = 5,
        units = "cm",
        scale = 1.3)


# Experiment 3 entropy ####
df2_exp3 <- df2_exp1 %>% filter(pretrained == "p")
df2_exp3$training_dat <- "balanced"
df2_exp3 <- df2_exp3 %>% select(Metric, gt, accuracy, accuracy_SE, training_dat)

unbalanced_entropy <- read.csv("unbalanced_entropy_results.csv")
unbalanced_entropy <- unbalanced_entropy %>% filter(Metric != "Overall Accuracy") %>%
  select(-Bin.Sample.Size)

unbalanced_entropy_split <- unbalanced_entropy %>% pivot_longer(-1) %>%
  separate(value,
           into = c("mean", "SE"),
           sep = "\\s*\\+/-\\s*",
           convert = TRUE) %>%
  pivot_wider(names_from = name,
              values_from = c(mean, SE),
              names_glue = "{name}{ifelse(.value == 'SE', '_SE', '')}")

unbalanced_entropy_long <- unbalanced_entropy_split %>%
  pivot_longer(
    cols = -Metric,
    names_to = "name",
    values_to = "accuracy"
  ) %>%
  mutate(
    val = ifelse(grepl("_SE$", name), "SE", "mean"),
    model = sub("_SE$", "", name)
  ) %>%
  select(Metric, model, val, accuracy)

unbalanced_entropy_long$gt <- gsub("X17_unbalanced_p_", "", unbalanced_entropy_long$model)
unbalanced_entropy_long$gt <- gsub(".", "", unbalanced_entropy_long$gt, fixed = TRUE)
unbalanced_entropy_long$gt <- factor(unbalanced_entropy_long$gt, levels = c("100", "90", "66"))
unbalanced_entropy_long$training_dat <- "unbalanced"

unbalanced_entropy_long <- unbalanced_entropy_long %>%
  pivot_wider(
    names_from = val,
    values_from = accuracy,
    names_prefix = "accuracy_"
  )
unbalanced_entropy_long$accuracy <- unbalanced_entropy_long$accuracy_mean
unbalanced_entropy_long <- unbalanced_entropy_long %>% select(Metric, gt, accuracy, accuracy_SE, training_dat)

df2_exp3 <- rbind(df2_exp3, unbalanced_entropy_long)
df2_exp3$training_dat <- as.factor(df2_exp3$training_dat)

colpal <- brewer.pal(7, "Greens")
p5 <- ggplot(df2_exp3, aes(x = factor(gt), y = accuracy, fill = training_dat)) +
  geom_col(position = position_dodge(width = 0.9), width = 0.8, alpha = colapha) +
  geom_errorbar(
    aes(ymin = accuracy - accuracy_SE,
        ymax = accuracy + accuracy_SE),
    position = position_dodge(width = 0.9),
    width = 0.2) +
  facet_wrap(~ Metric, nrow = 1) +
  scale_colour_manual(
    values = c(balanced  = colpal[3],
               unbalanced  =  colpal[7]),
    guide = "none") +
  scale_fill_manual(
    values = c(balanced  = colpal[3],
               unbalanced  =  colpal[7]),
    labels = c(balanced  = "Balanced",
               unbalanced  = "Unbalanced")) +
  labs(x = "Training label agreement threshold (%)",
       y = "Accuracy ± SE",
       fill = "Training data") +
  coord_cartesian(ylim = c(0.4, 1)) +
  theme_bw()
p5

setwd("C:/temp/entropy_tables")
ggsave2(p5,
        filename = "plot_test5.jpg",
        dpi = 600,
        width = 21,
        height = 5,
        units = "cm",
        scale = 1.3)


# Grid with multiple experiments ####

p1 <- p1 + theme(legend.key.width = unit(0.7, "cm"))
p2 <- p2 + theme(legend.key.width = unit(0.7, "cm"),
                 legend.key.height = unit(0.9, "cm"))
p5 <- p5 + theme(legend.key.width = unit(0.7, "cm"))


grid1 <- plot_grid(p1, p2, p5, nrow = 3, labels = "AUTO", align = "v")
grid1
ggsave2(grid1,
        filename = "plot_test_grid1.png",
        dpi = 600,
        width = 21,
        height = 10,
        units = "cm",
        scale = 1.2)

# Inlcuding not pre-trained and Imagenet bars in panel B ####
df2_exp1$treatment <- df2_exp1$pretrained
df2_exp2$treatment <- as.character(df2_exp2$treatment)

df2_exp2a <- df2_exp2 %>% select(Metric, pretrained, gt, accuracy, accuracy_SE, treatment)

df2_both <- rbind(df2_exp1, df2_exp2a)

df2_both$treatment <- factor(df2_both$treatment, levels = c("np",
                                                            "np.100",
                                                            "np.66",
                                                            "p",
                                                            "p.100",
                                                            "p.66"))
colpal <- brewer.pal(7, "YlOrRd")
colpal <- colpal[2:7]
p3 <- ggplot(df2_both, aes(x = factor(gt), y = accuracy, fill = treatment)) +
  geom_col(position = position_dodge(width = 0.9), width = 0.8, alpha = colapha) +
  geom_errorbar(
    aes(ymin = accuracy - accuracy_SE,
        ymax = accuracy + accuracy_SE),
    position = position_dodge(width = 0.9),
    width = 0.2) +
  facet_wrap(~ Metric, nrow = 1) +
  scale_colour_manual(
    values = c(np = colpal[1],
               np.100 = colpal[3],
               np.66 = colpal[4],
               p = colpal[2],
               p.100 = colpal[5],
               p.66 = colpal[6]),
    guide = "none") +
  scale_fill_manual(
    values = c(np = colpal[1],
               np.100 = colpal[3],
               np.66 = colpal[4],
               p = colpal[2],
               p.100 = colpal[5],
               p.66 = colpal[6]),
    labels = c(np = "Not pretrained",
               np.100 = "100% Serengeti",
               np.66 = "66% Serengeti",
               p = "ImageNet",
               p.100 = "ImageNet & \n100% Serengeti",
               p.66 = "ImageNet & \n66% Serengeti")) +
  labs(x = "Training label agreement threshold (%)",
       y = "Accuracy ± SE",
       fill = "Pretraining") +
  coord_cartesian(ylim = c(0.4, 1)) +
  theme_bw()
p3

p3 <- p3 + theme(legend.key.width = unit(0.7, "cm"),
                 legend.key.height = unit(0.8, "cm"))

grid2 <- plot_grid(p1 + theme(legend.justification = c(0,1)),
                   p3 + theme(legend.justification = c(0,0.5)),
                   p5 + theme(legend.justification = c(0,1)), nrow = 3, labels = "AUTO", align = "v")
grid2
ggsave2(grid2,
        filename = "plot_test_grid2.png",
        dpi = 600,
        width = 21,
        height = 14,
        units = "cm",
        scale = 1.2)


# Computational cost (epochs) ####
epochs <- read.csv("epochs_long.csv")
epochs$treatment <- factor(epochs$treatment, levels = c("np",
                                                            "np.100",
                                                            "np.66",
                                                            "p",
                                                            "p.100",
                                                            "p.66"))
epochs$gt <- factor(epochs$gt, levels = c("100", "90", "66"))
p4 <- ggplot(epochs, aes(x = gt, y = Epochs_mean, fill = treatment)) +
  geom_col(position = position_dodge(width = 0.9), width = 0.8, alpha = colapha) +
  geom_errorbar(
    aes(ymin = Epochs_mean - Epochs_SE,
        ymax = Epochs_mean + Epochs_SE),
    position = position_dodge(width = 0.9),
    width = 0.2) +
  scale_colour_manual(
    values = c(np = colpal[1],
               np.100 = colpal[3],
               np.66 = colpal[4],
               p = colpal[2],
               p.100 = colpal[5],
               p.66 = colpal[6]),
    guide = "none") +
  scale_fill_manual(
    values = c(np = colpal[1],
               np.100 = colpal[3],
               np.66 = colpal[4],
               p = colpal[2],
               p.100 = colpal[5],
               p.66 = colpal[6]),
    labels = c(np = "Not pretrained",
               np.100 = "100% Serengeti",
               np.66 = "66% Serengeti",
               p = "ImageNet",
               p.100 = "ImageNet & \n100% Serengeti",
               p.66 = "ImageNet & \n66% Serengeti")) +
  labs(x = "Training label agreement threshold (%)",
       y = "Epochs (mean ± SD)",
       fill = "Pretraining") +
  coord_cartesian(ylim = c(0, 55)) +
  theme_bw()
p4

p4 <- p4 + theme(legend.key.width = unit(0.7, "cm"),
                    legend.key.height = unit(0.8, "cm"))

ggsave2(p4,
        filename = "plot_test4.jpg",
        dpi = 600,
        width = 10,
        height = 5,
        units = "cm",
        scale = 1.3)

# Sample size for unbalanced dataset as proportion of most abundant class ####
setwd("C:/temp/entropy_tables")

samplesize <- read.csv("species_sample_size.csv")

colnames(samplesize) <- c("species", "66", "90", "100")

samplesize[nrow(samplesize)+1L,] <- c("all", 0, 0, 0)

samplesize$`66` <- as.integer(samplesize$`66`)
samplesize$`90` <- as.integer(samplesize$`90`)
samplesize$`100` <- as.integer(samplesize$`100`)

samplesize$`66` <- samplesize$`66` / max(samplesize$`66`)
samplesize$`90` <- samplesize$`90` / max(samplesize$`90`)
samplesize$`100` <- samplesize$`100` / max(samplesize$`100`)


samplesize_long <- samplesize %>%
  pivot_longer(-1,
               names_to = "gt",
               values_to = "count")
samplesize_long$gt <- factor(samplesize_long$gt,
                             levels = c("100", "90", "66"))

sp_order <- c("all",
              "impala",
              "guineafowlvulturine",
              "zebraplains",
              "dikdik",
              "elephant",
              "zebragrevys",
              "baboon",
              "giraffe",
              "guineafowlhelmeted",
              "buffalo",
              "birdother",
              "hare",
              "hippo",
              "livestock",
              "vervetmonkey",
              "camel",
              "warthog"
)

sp_labels <- c("Overall accuracy",
               "Impala",
               "Vulturine Guineafowl",
               "Plains Zebra",
               "Dikdik",
               "Elephant",
               "Grévy's zebra",
               "Baboon",
               "Giraffe",
               "Helmeted Guineafowl",
               "Buffalo",
               "Bird (other)",
               "Hare",
               "Hippo",
               "Livestock",
               "Vervet Monkey",
               "Camel",
               "Warthog")

sp_labels <- paste0(sp_labels, "            ")
sp_labels[1] <- "Overall accuracy"

sp_labels <- as.data.frame(cbind(sp_order, sp_labels))
colnames(sp_labels) <- c("species", "sp_label")

samplesize_long <- merge(samplesize_long, sp_labels)

samplesize_long$species <- factor(samplesize_long$species,
                                  levels = rev(sp_order))

samplesize_long$sp_label <- factor(samplesize_long$sp_label,
                                   levels = rev(sp_labels$sp_label))

#colpal <- c("#CBEBB4", "#9AD7B8", "#67C4BE", "#2EA3C2", "#2163AA", "#1F2F86")
colpal <- brewer.pal(6, "RdPu")

p_samplesize_prop <- ggplot(samplesize_long, aes(x = sp_label, y = count, fill = gt)) +
  geom_col(position = "dodge", width = 0.7) +
  labs(
    x = "Species",
    y = "Relative training samples",
    fill = "Training\nagreement\nthreshold (%)") +
  scale_fill_manual(values = colpal[c(2,4,6)], guide = guide_legend(reverse = TRUE)) +
  theme_bw() +
  coord_flip() +
  theme(
    legend.position = c(0.95, 0.02),
    legend.justification = c(1, 0), 
    legend.background = element_rect(fill = "white", colour = "grey85", linewidth = 0.5) 
  )
p_samplesize_prop

p_samplesize_prop_nolegend <- p_samplesize_prop +
  theme(legend.position = "none")
p_samplesize_prop_nolegend

samplesize_long2 <- samplesize_long %>% filter(sp_label != "Overall accuracy")
p_samplesize_prop2 <- ggplot(samplesize_long2, aes(x = sp_label, y = count, fill = gt)) +
  geom_col(position = "dodge", width = 0.7) +
  labs(
    x = "Species",
    y = "Relative training samples",
    fill = "Training\nagreement\nthreshold (%)") +
  scale_fill_manual(values = colpal[c(2,4,6)], guide = guide_legend(reverse = TRUE)) +
  theme_bw() +
  coord_flip() +
  theme(
    legend.position = c(0.95, 0.02),
    legend.justification = c(1, 0), 
    legend.background = element_rect(fill = "white", colour = "grey85", linewidth = 0.5) 
  )
p_samplesize_prop2

setwd("C:/temp/entropy_tables")
ggsave2(p_samplesize_prop2,
        filename = "p_samplesize_prop2.jpg",
        dpi = 600,
        width = 21,
        height = 10,
        units = "cm",
        scale = 1.2)

# Training sample size for unbalanced dataset ####
setwd("C:/temp/entropy_tables")

samplesize <- read.csv("species_sample_size.csv")

colnames(samplesize) <- c("species", "66", "90", "100")

samplesize[nrow(samplesize)+1L,] <- c("all", 0, 0, 0)

samplesize$`66` <- as.integer(samplesize$`66`)
samplesize$`90` <- as.integer(samplesize$`90`)
samplesize$`100` <- as.integer(samplesize$`100`)

samplesize_long <- samplesize %>%
  pivot_longer(-1,
               names_to = "gt",
               values_to = "count")
samplesize_long$gt <- factor(samplesize_long$gt,
                             levels = c("100", "90", "66"))

sp_order <- c("all",
              "impala",
              "guineafowlvulturine",
              "zebraplains",
              "dikdik",
              "elephant",
              "zebragrevys",
              "baboon",
              "giraffe",
              "guineafowlhelmeted",
              "buffalo",
              "birdother",
              "hare",
              "hippo",
              "livestock",
              "vervetmonkey",
              "camel",
              "warthog"
)

sp_labels <- c("Overall accuracy",
               "Impala",
               "Vulturine Guineafowl",
               "Plains Zebra",
               "Dikdik",
               "Elephant",
               "Grévy's zebra",
               "Baboon",
               "Giraffe",
               "Helmeted Guineafowl",
               "Buffalo",
               "Bird (other)",
               "Hare",
               "Hippo",
               "Livestock",
               "Vervet Monkey",
               "Camel",
               "Warthog")

sp_labels <- paste0(sp_labels, "            ")
sp_labels[1] <- "Overall accuracy"

sp_labels <- as.data.frame(cbind(sp_order, sp_labels))
colnames(sp_labels) <- c("species", "sp_label")

samplesize_long <- merge(samplesize_long, sp_labels)

samplesize_long$species <- factor(samplesize_long$species,
                                  levels = rev(sp_order))

samplesize_long$sp_label <- factor(samplesize_long$sp_label,
                                   levels = rev(sp_labels$sp_label))

#colpal <- c("#CBEBB4", "#9AD7B8", "#67C4BE", "#2EA3C2", "#2163AA", "#1F2F86")
colpal <- brewer.pal(6, "RdPu")

p_samplesize <- ggplot(samplesize_long, aes(x = sp_label, y = count, fill = gt)) +
  geom_col(position = "dodge", width = 0.7) +
  labs(
    x = "Species",
    y = "Training sample size",
    fill = "Training\nagreement\nthreshold (%)") +
  scale_fill_manual(values = colpal[c(2,4,6)], guide = guide_legend(reverse = TRUE)) +
  theme_bw() +
  coord_flip() +
  theme(
    legend.position = c(0.95, 0.02),
    legend.justification = c(1, 0), 
    legend.background = element_rect(fill = "white", colour = "grey85", linewidth = 0.5) 
  )
p_samplesize

p_samplesize_nolegend <- p_samplesize +
  theme(legend.position = "none")
p_samplesize_nolegend

# Species-specific accuracy unbalanced vs balanced ####
results <- read.csv("average_model_raw_numbers.csv")

results_diff <- results
results_diff$diff.66 <- results_diff$Pretrained.unbalanced.66. - results_diff$Pretrained.balanced.66.
results_diff$diff.90 <- results_diff$Pretrained.unbalanced.90. - results_diff$Pretrained.balanced.90.
results_diff$diff.100 <- results_diff$Pretrained.unbalanced.100. - results_diff$Pretrained.balanced.100.

results_diff <- results_diff %>% select(species, diff.66, diff.90, diff.100) #%>%
  #filter(species != "all")

results_diff_long <- results_diff %>% 
  pivot_longer(-1,
               names_to = "gt",
               values_to = "accuracy")

#sp_labels$sp_label[sp_labels$species == "all"] <- "Overall accuracy"

results_diff_long <- merge(results_diff_long, sp_labels)

results_diff_long$species <- factor(results_diff_long$species,
                                  levels = rev(sp_order))

results_diff_long$sp_label <- factor(results_diff_long$sp_label,
                                   levels = rev(sp_labels$sp_label))

results_diff_long$gt <- gsub("diff.", "", results_diff_long$gt)
results_diff_long$gt <- factor(results_diff_long$gt,
                             levels = c("100", "90", "66"))

p_diff <- ggplot(results_diff_long, aes(x = sp_label, y = accuracy, fill = gt)) +
  geom_col(position = "dodge", width = 0.7) +
  labs(
    x = "Species",
    y = "Difference in accuracy (unbalanced - balanced)",
    fill = "Training\nagreement\nthreshold (%)") +
  scale_fill_manual(values = colpal[c(2,4,6)], guide = guide_legend(reverse = TRUE)) +
  coord_flip() +
  theme_bw()
p_diff

p_diff_nolabs <- p_diff +
  theme(
    axis.text.y = element_blank(),   # remove species labels
    axis.title.y = element_blank(),  # remove "Species" title (now on vertical axis)
    legend.position = c(0.98, 0.02),
    legend.justification = c(1, 0),
    legend.background = element_rect(
      fill = "white",
      colour = "grey85",
      linewidth = 0.5
    )
  )
p_diff_nolabs

p_diff_nolabs_nolegend <- p_diff_nolabs +
  theme(legend.position = "none")


p_grid_unbalanced <- plot_grid(p_samplesize, p_diff_nolabs_nolegend, ncol = 2)
p_grid_unbalanced

setwd("C:/temp/entropy_tables")
ggsave2(p_grid_unbalanced,
        filename = "p_grid_unbalanced.png",
        dpi = 600,
        width = 21,
        height = 21,
        units = "cm",
        scale = 1.2)

# Species accuracy heatmap in unbalanced dataset ####
results <- read.csv("average_model_raw_numbers.csv")

results_unbalanced <- results %>% select(species,
                                       Pretrained.unbalanced.100.,
                                       Pretrained.unbalanced.90.,
                                       Pretrained.unbalanced.66.,
                                       Volunteer)

results_unbalanced_long <- results_unbalanced %>%
  pivot_longer(-1,
               names_to = "category",
               values_to = "accuracy")

results_unbalanced_long$gt <- sub(".*\\.(\\d+)\\.$", "\\1", results_unbalanced_long$category)
results_unbalanced_long$gt <- factor(results_unbalanced_long$gt, 
                                     levels = c("100", "90", "66", "Volunteer"),
                                     labels = c("100%", "90%", "66%", "Volunteer"))

#results_unbalanced_long <- results_unbalanced_long %>% filter(species != "all")
sp_order <- c("all",
              "impala",
              "guineafowlvulturine",
              "zebraplains",
              "dikdik",
              "elephant",
              "zebragrevys",
              "baboon",
              "giraffe",
              "guineafowlhelmeted",
              "buffalo",
              "birdother",
              "hare",
              "hippo",
              "livestock",
              "vervetmonkey",
              "camel",
              "warthog"
)
results_unbalanced_long$species <- factor(results_unbalanced_long$species,
                                          levels = rev(sp_order))

#colpal <- c("#CBEBB4", "#9AD7B8", "#67C4BE", "#2EA3C2", "#2163AA", "#1F2F86")
colpal <- brewer.pal(7, "YlGnBu")
colpal_cont <- colorRampPalette(colpal)(100)

p_heatmap_unbalanced <- ggplot(results_unbalanced_long, aes(x = gt, y = species, fill = accuracy)) +
  geom_tile() +
  scale_fill_gradientn(colours = colpal_cont,
                       name = "Test Accuracy",
                       limits = c(0.6, 1),
                       guide = guide_colorbar(
                         barheight = unit(0.85, "snpc"),
                         title.position = "right")) +
  labs(x = "          Training agreement threshold", y = NULL, fill = "Accuracy") +
  geom_vline(xintercept = 3.5, col = "white") +
  theme_minimal() +
  theme(
    legend.position = "right",
    legend.title = element_text(angle = 90, vjust = 1, hjust = 0.5),
    axis.title.y = element_blank(), 
    axis.text.y  = element_blank(),
    axis.ticks.y = element_blank()
  )
p_heatmap_unbalanced



p_heatmap_unbalanced_nolegend <- p_heatmap_unbalanced +
  theme(legend.position = "none")

heatmap_legend <- get_legend(p_heatmap_unbalanced)
categories_legend <- get_legend(p_samplesize)
legends_grid <- plot_grid(categories_legend, heatmap_legend, nrow = 1)

p_grid_unbalanced2 <- plot_grid(p_samplesize, 
                                p_heatmap_unbalanced, 
                                p_diff_nolabs_nolegend,  
                                ncol = 3,
                                rel_widths = c(1.1, 0.8, 0.95))
p_grid_unbalanced2

setwd("C:/temp/entropy_tables")
ggsave2(p_grid_unbalanced2,
        filename = "p_grid_unbalanced2.png",
        dpi = 600,
        width = 21,
        height = 12,
        units = "cm",
        scale = 1.2)

p_grid_unbalanced2a <- plot_grid(p_samplesize_prop, 
                                p_heatmap_unbalanced, 
                                p_diff_nolabs_nolegend,  
                                ncol = 3,
                                rel_widths = c(1.1, 0.8, 0.95))
p_grid_unbalanced2a

setwd("C:/temp/entropy_tables")
ggsave2(p_grid_unbalanced2a,
        filename = "p_grid_unbalanced2a.png",
        dpi = 600,
        width = 21,
        height = 12,
        units = "cm",
        scale = 1.2)

# Confusion matrices for supplement ####
setwd("C:/temp/entropy_tables")
cmat_b_100 <- read.csv("confusion_matrix_balanced_pretrained_100_.csv")
cmat_b_66 <- read.csv("confusion_matrix_balanced_pretrained_66_.csv")
cmat_u_100 <- read.csv("confusion_matrix_unbalanced_pretrained_100_.csv")
cmat_u_66 <- read.csv("confusion_matrix_unbalanced_pretrained_66_.csv")

sp_order <- c("impala",
              "guineafowlvulturine",
              "zebraplains",
              "dikdik",
              "elephant",
              "zebragrevys",
              "baboon",
              "giraffe",
              "guineafowlhelmeted",
              "buffalo",
              "birdother",
              "hare",
              "hippo",
              "livestock",
              "vervetmonkey",
              "camel",
              "warthog"
)

sp_labs <- c("Impala",
               "Vulturine Guineafowl",
               "Plains Zebra",
               "Dikdik",
               "Elephant",
               "Grévy's zebra",
               "Baboon",
               "Giraffe",
               "Helmeted Guineafowl",
               "Buffalo",
               "Bird (other)",
               "Hare",
               "Hippo",
               "Livestock",
               "Vervet Monkey",
               "Camel",
               "Warthog")


# Read and label datasets
cmat_b_100$dataset <- "Balanced"
cmat_b_100$train_prop <- "100% threshold"

cmat_b_66$dataset <- "Balanced"
cmat_b_66$train_prop <- "66% threshold"

cmat_u_100$dataset <- "Unbalanced"
cmat_u_100$train_prop <- "100% threshold"

cmat_u_66$dataset <- "Unbalanced"
cmat_u_66$train_prop <- "66% threshold"

# Combine all data
cm_all <- bind_rows(cmat_b_100, cmat_b_66, cmat_u_100, cmat_u_66)

# Species labels
sp_labels_true <- data.frame(
  true_label = sp_order,
  true_label2 = sp_labs
)

sp_labels_pred <- data.frame(
  predicted_label = sp_order,
  predicted_label2 = sp_labs
)

# Reshape
cm_long <- cm_all %>%
  pivot_longer(
    cols = all_of(sp_order),
    names_to = "predicted_label",
    values_to = "proportion"
  ) %>%
  left_join(sp_labels_true, by = "true_label") %>%
  left_join(sp_labels_pred, by = "predicted_label")

# Factor ordering
cm_long$true_label2 <- factor(cm_long$true_label2, levels = rev(sp_labs))
cm_long$predicted_label2 <- factor(cm_long$predicted_label2, levels = sp_labs)

# Colour palette
colpal <- c("#F4F9FE", "#C7DBEF", "#61A7D2", "#1B6AAF", "#08326E")
colpal_cont <- colorRampPalette(colpal)(100)

# Plot
p_cmat <- ggplot(cm_long, aes(x = predicted_label2, y = true_label2, fill = proportion)) +
  geom_tile(color = "white", linewidth = 0.5) +
  geom_text(
    aes(
      label = sprintf("%.2f", proportion),
      color = true_label2 == predicted_label2
    ),
    size = 3
  ) +
  scale_color_manual(values = c("FALSE" = "black", "TRUE" = "white"), guide = "none") +
  scale_fill_gradientn(colours = colpal_cont,
                       name = "Proportion (per-row)",
                       limits = c(0, 1),
                       guide = guide_colorbar(
                         barheight = unit(0.25, "snpc"),
                         title.position = "right")) +
  facet_grid(dataset ~ train_prop) +
  coord_equal() +
  labs(
    x = "Predicted",
    y = "True"
  ) +
  theme_minimal() +
  theme(
    panel.grid = element_blank(),
    
    # ticks
    axis.ticks = element_line(color = "black", linewidth = 0.6),
    axis.ticks.length = unit(0.2, "cm"),
    
    axis.text.x = element_text(angle = 45, hjust = 1),
    axis.title = element_text(face = "bold"),
    
    # facet labels
    strip.text = element_text(face = "bold"),
    
    legend.position = "right",
    legend.title = element_text(angle = 90, vjust = 1, hjust = 0.5),
  )

p_cmat

setwd("C:/temp/entropy_tables")
ggsave2(p_cmat,
        filename = "cmat_grid.png",
        dpi = 600,
        width = 21,
        height = 21,
        units = "cm",
        scale = 1.5,
        bg = "white")

# Snapshot Serengeti results for supplement ####
setwd("C:/temp/entropy_tables")
serengeti_entropy <- read.csv("serengeti_entropy_results.csv")

serengeti_entropy <- serengeti_entropy %>% select(-Bin.Sample.Size)

serengeti_entropy_split <- serengeti_entropy %>% pivot_longer(-1) %>%
  separate(value,
           into = c("mean", "SE"),
           sep = "\\s*\\+/-\\s*",
           convert = TRUE) %>%
  pivot_wider(names_from = name,
              values_from = c(mean, SE),
              names_glue = "{name}{ifelse(.value == 'SE', '_SE', '')}")

serengeti_entropy_long <- serengeti_entropy_split %>%
  pivot_longer(
    cols = -Metric,
    names_to = "name",
    values_to = "accuracy"
  ) %>%
  mutate(
    val = ifelse(grepl("_SE$", name), "SE", "mean"),
    model = sub("_SE$", "", name)
  ) %>%
  select(Metric, model, val, accuracy)

serengeti_entropy_long$gt <- sub(".*_(\\d+)\\.$", "\\1", serengeti_entropy_long$model)
serengeti_entropy_long$gt <- factor(serengeti_entropy_long$gt, levels = c("100", "90", "66"))
serengeti_entropy_long$pretrained <- sub("^s_(np|p)_\\d+\\.$", "\\1", serengeti_entropy_long$model)
serengeti_entropy_long$pretrained <- factor(serengeti_entropy_long$pretrained, levels = c("np", "p"))

serengeti_entropy_long <- serengeti_entropy_long %>%
  pivot_wider(
    names_from = val,
    values_from = accuracy,
    names_prefix = "accuracy_"
  )
serengeti_entropy_long$accuracy <- serengeti_entropy_long$accuracy_mean
serengeti_entropy_long <- serengeti_entropy_long %>% select(Metric, gt, accuracy, accuracy_SE, pretrained)

serengeti_entropy_long <- serengeti_entropy_long %>% filter(Metric != "Overall Accuracy")

colpal <- brewer.pal(7, "YlOrRd")
colpal <- colpal[2:7]
colapha <- 1 # Transparency

p_entropy_serengeti <- ggplot(serengeti_entropy_long, aes(x = factor(gt), y = accuracy, fill = pretrained)) +
  geom_col(position = position_dodge(width = 0.9), width = 0.8, alpha = colapha) +
  geom_errorbar(
    aes(ymin = accuracy - accuracy_SE,
        ymax = accuracy + accuracy_SE),
    position = position_dodge(width = 0.9),
    width = 0.2) +
  facet_wrap(~ Metric, nrow = 1) +
  scale_colour_manual(
    values = c(np = colpal[1],
               p =  colpal[2]),
    guide = "none") +
  scale_fill_manual(
    values = c(np = colpal[1],
               p =  colpal[2]),
    labels = c(np = "Not pretrained",
               p = "Imagenet")) +
  labs(x = "Training label agreement threshold (%)",
       y = "Accuracy ± SE",
       fill = "Pretraining") +
  coord_cartesian(ylim = c(0.3, 1)) +
  theme_bw()
p_entropy_serengeti


results_serengeti <- read.csv("serengeti_average_species_recall_accuracy.csv" )

results_serengeti_long <- results_serengeti %>%
  pivot_longer(-1,
               names_to = "category",
               values_to = "accuracy")

results_serengeti_long$gt <- sub(".*\\.(\\d+)\\.$", "\\1", results_serengeti_long$category)
results_serengeti_long$gt <- factor(results_serengeti_long$gt, 
                                    levels = c("100", "90", "66", "Volunteer"),
                                    labels = c("100%", "90%", "66%", "Volunteer"))

#results_serengeti_long <- results_serengeti_long %>% filter(species != "all")
sp_order <- c("all",
              "wildebeest",
              "zebra",
              "buffalo",
              "gazelleThomsons",
              "hartebeest",
              "giraffe",
              "warthog",
              "elephant",
              "impala",
              "gazelleGrants",
              "hippopotamus",
              "hyenaSpotted",
              "guineaFowl",
              "lion",
              "baboon",
              "ostrich"
)

sp_labels <- c("Overall accuracy",
               "Wildebeest",
               "Zebra",
               "Buffalo",
               "Thomson's Gazelle",
               "Hartebeest",
               "Giraffe",
               "Warthog",
               "Elephant",
               "Impala",
               "Grant's Gazelle",
               "Hippopotamus",
               "Spotted hyena",
               "Guineafowl",
               "Lion",
               "Baboon",
               "Ostrich"
               )

sp_labels <- paste0(sp_labels, "            ")
sp_labels[1] <- "Overall accuracy"

sp_labels <- as.data.frame(cbind(sp_order, sp_labels))
colnames(sp_labels) <- c("species", "sp_label")

results_serengeti_long <- merge(results_serengeti_long, sp_labels)


results_serengeti_long$species <- factor(results_serengeti_long$species,
                                         levels = rev(sp_order))
results_serengeti_long$sp_label <- factor(results_serengeti_long$sp_label,
                                         levels = rev(sp_labels$sp_label))

results_serengeti_long$category <- gsub("balanced", "", results_serengeti_long$category)
results_serengeti_long$category <- gsub(".", "", results_serengeti_long$category, fixed = TRUE)

results_serengeti_long$category <- factor(results_serengeti_long$category,
                                          levels = c("Notpretrained100",
                                                     "Notpretrained90",
                                                     "Notpretrained66",
                                                     "Pretrained100",
                                                     "Pretrained90",
                                                     "Pretrained66",
                                                     "Volunteer"))

#colpal <- c("#CBEBB4", "#9AD7B8", "#67C4BE", "#2EA3C2", "#2163AA", "#1F2F86")
colpal <- brewer.pal(7, "YlGnBu")
colpal_cont <- colorRampPalette(colpal)(100)


p_heatmap_serengeti <- ggplot(
  results_serengeti_long,
  aes(x = category, y = sp_label, fill = accuracy)
) +
  geom_tile() +
  scale_x_discrete(
    labels = c(
      "100%\nNot pretrained",
      "90%\nNot pretrained",
      "66%\nNot pretrained",
      "100%\nImageNet",
      "90%\nImageNet",
      "66%\nImageNet",
      "Volunteer"
    ),
    guide = ggh4x::guide_axis_nested(delim = "\n")
  ) +
  scale_fill_gradientn(
    colours = colpal_cont,
    name = "Test Accuracy",
    limits = c(0.6, 1),
    guide = guide_colorbar(
      barheight = unit(0.55, "snpc"),
      title.position = "right"
    )
  ) +
  labs(x = "Training agreement threshold & pretraining", y = NULL, fill = "Accuracy") +
  geom_vline(xintercept = 3.5, col = "white") +
  geom_vline(xintercept = 6.5, col = "white") +
  theme_minimal() +
  theme(
    legend.position = "right",
    legend.title = element_text(angle = 90, vjust = 1, hjust = 0.5),
    axis.text.x = element_text(lineheight = 0.9)
  )

p_heatmap_serengeti


p_grid_serengeti <- plot_grid(p_entropy_serengeti, 
                              p_heatmap_serengeti,
                              nrow = 2,
                              rel_heights = c(0.4,1),
                              labels = "AUTO",
                              align = "v")
p_grid_serengeti

ggsave2(p_grid_serengeti,
        filename = "p_grid_serengeti.png",
        dpi = 600,
        width = 21,
        height = 21,
        units = "cm",
        scale = 1.2)
